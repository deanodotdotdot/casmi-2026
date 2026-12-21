"""Shared paths, native multi-adduct spectral views, hardened zero-leakage exclusions, tautomer/isotope hygiene,
and real `combined.parquet` adduct-count auditing for GLACIER v3 (Positive + Negative)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT  # noqa: E402

BUILD = OUT / "glacier_v3"
POS_TABLE_DIR = BUILD / "pos_table"
NEG_TABLE_DIR = BUILD / "neg_table"
POS_RIVALS_DIR = BUILD / "pos_rivals"
NEG_RIVALS_DIR = BUILD / "neg_rivals"
POS_TRAIN_DIR = BUILD / "pos_train"
NEG_TRAIN_DIR = BUILD / "neg_train"
DOWNSTREAM_DIR = BUILD / "downstream"
COLAB_DIR = BUILD / "colab"
RESULTS_DIR = ROOT / "pipeline" / "results" / "glacier_v3"

# Shared read-only inputs (main checkout)
COMBINED = INPUTS / "clean" / "combined.parquet"
ISOMER_INDEX = INPUTS / "formula_to_isomer" / "index"
PLACEHOLDER = INPUTS / "predict" / "placeholder_answers.parquet"
ALL_MOLECULES = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"
GLACIER_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"
SHIPPED_POS_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
SHIPPED_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
FROZEN = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

# Adduct families and spectral constants
PROTON = 1.007276
NH4 = 18.033823
CL = 34.969402
HCOOH = 46.005479
H2O = 18.010565

POS_V3_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M-2H2O+H]+",
)
POS_V3_ADDUCT_SET = frozenset(POS_V3_ADDUCTS)
NEG_V3_ADDUCTS: tuple[str, ...] = (
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
NEG_V3_ADDUCT_SET = frozenset(NEG_V3_ADDUCTS)

POS_V3_LOSSES: tuple[str, ...] = ("H2O", "2H2O")
NEG_V3_LOSSES: tuple[str, ...] = ("H2O", "2H2O", "CO2", "CO")

ION_LOSS: dict[str, float] = {
    "[M+NH4]+": NH4 - PROTON,
    "[M+CH2O2-H]-": HCOOH,
    "[M+Cl]-": CL + PROTON,
}
PLUSKAL_CL_CONTAMINANT_MZ = 173.54
PLUSKAL_CL_CONTAMINANT_TOL_DA = 0.02

TOL_DA = 0.01
TOL_PPM = 15.0
TERM_FLOOR = 0.005
TERM_MEASURED_TOP = 60
TERM_SIMULATED_TOP = 100
TERM_BELOW_PRECURSOR = 1.5
FULL_ABOVE_PRECURSOR = 0.05
FULL_TOP = 100
GLACIER_UPPER_LIMIT = 1500.0
GLACIER_NUM_BINS = 150000
GLACIER_SCALE = (GLACIER_NUM_BINS - 1) / GLACIER_UPPER_LIMIT

BAD_LABEL_FLAGS = frozenset({"low_resolution", "ion_trap_cid", "charged_structure", "chimeric"})
ALLOWED_INSTRUMENTS = ("Orbitrap", "QTOF", "timsTOF")
HIGH_MW_THRESHOLD = 500.0

NP_LIBS = frozenset({
    "enveda-np-examples",
    "tims_bench:plant_spikein_lib",
    "boku_flavonoids",
    "cembio_oxylipins",
    "mona_natural_products:BEH_C18_Natural_Products_Pos",
    "mona_natural_products:BEH_C18_Natural_Products_Neg",
    "mona_natural_products:VF-NPL-QE",
    "mona_natural_products:VF-NPL-QTOF",
    "massbank_2026.03",
    "mona",
    "massbank",
    "riken",
    "pluskal_ms2",
    "msdial",
})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_json(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n")
    tmp.rename(path)


def shown(path: str | Path) -> str:
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


@contextlib.contextmanager
def tf32_disabled():
    """Temporarily disable CUDA TF32 matmul/cuDNN for strict FP32 GPU-CPU eval/simulation parity."""
    import torch

    if not torch.cuda.is_available():
        yield
        return
    prev_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cd = bool(torch.backends.cudnn.allow_tf32)
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd
        torch.set_float32_matmul_precision(prev_prec)


def default_sibling_path(rel_worktree: str, *parts: str) -> Path | None:
    shared = INPUTS.joinpath(*parts)
    if shared.exists():
        return shared
    sib = ROOT.parent.joinpath(rel_worktree, "build", *parts)
    if sib.exists():
        return sib
    return None


def default_pos_gate_dir() -> Path | None:
    return default_sibling_path("mass-spec-exp-simulator-timstof", "simulator_timstof", "gate")


def default_neg_gate_dir() -> Path | None:
    return default_sibling_path("mass-spec-exp-glacier-neg", "glacier_neg", "gate")


def default_pos_table_dir_v1() -> Path | None:
    return default_sibling_path("mass-spec-exp-simulator-timstof", "simulator_timstof", "table")


def default_neg_table_dir_v1() -> Path | None:
    return default_sibling_path("mass-spec-exp-glacier-neg", "glacier_neg", "table")


# ------------------------------------------------------------------------------------------------ RDKit chemical classes & hygiene

_CLASS_SMARTS_RAW: dict[str, str] = {
    "sugar_ring": "[C;R1;X4]1[O;R1][C;R1;X4][C;R1;X4]([O,N])[C;R1;X4]([O,N])[C;R1;X4]1",
    "furanose": "[C;R1;X4]1[O;R1][C;R1;X4][C;R1;X4]([O,N])[C;R1;X4]1([O,N])",
    "glycoside_bond": "[C;R1;X4]([O;R1])([O,N;!R][#6])",
    "long_alkyl": "[CX4][CX4][CX4][CX4][CX4][CX4][CX4][CX4]",
    "carboxylic_acid": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[#6][CX3](=O)[OX2][#6]",
    "phosphate": "[PX4](=O)([O])[O]",
    "steroid_core": "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]3~[#6]~2~[#6]~[#6]~[#6]4~[#6]~3~[#6]~[#6]~[#6]~4",
    "chromone_flavone": "c1ccc2c(c1)occc2=O",
    "chroman_flavan": "c1ccc2c(c1)OCCC2",
    "phenol": "[OX2H]c1ccccc1",
}
_CLASS_SMARTS_PAT: dict[str, object] | None = None
_TAUT_ENUM = None


def _get_class_smarts() -> dict[str, object]:
    global _CLASS_SMARTS_PAT
    if _CLASS_SMARTS_PAT is None:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        _CLASS_SMARTS_PAT = {k: Chem.MolFromSmarts(v) for k, v in _CLASS_SMARTS_RAW.items()}
    return _CLASS_SMARTS_PAT


def _get_tautomer_enumerator():
    global _TAUT_ENUM
    if _TAUT_ENUM is None:
        from rdkit import RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        te = rdMolStandardize.TautomerEnumerator()
        # Match RDKit / clean.chem / organizer_identity defaults (1000 tautomers & transforms)
        te.SetMaxTautomers(1000)
        te.SetMaxTransforms(1000)
        _TAUT_ENUM = te
    return _TAUT_ENUM


def has_isotope_label(mol) -> bool:
    """Return True if any atom in an RDKit Mol carries a non-zero explicit isotope mass (e.g. D, 13C, 15N)."""
    return any(int(a.GetIsotope()) != 0 for a in mol.GetAtoms())


def tautomer_canonical_ik14(mol) -> str:
    """Return 14-char connectivity InChIKey of RDKit's canonical tautomer (falls back to plain IK14 on failure)."""
    from rdkit import Chem

    plain = Chem.MolToInchiKey(mol)[:14]
    try:
        t_mol = _get_tautomer_enumerator().Canonicalize(mol)
        if t_mol is not None:
            tik = Chem.MolToInchiKey(t_mol)
            if tik:
                return tik[:14]
    except Exception:  # noqa: BLE001
        pass
    return plain


def classify_structure_mol(mol) -> dict[str, object]:
    """Pure-RDKit zero-leakage chemical class and exact-MW tagging from a parsed RDKit Mol."""
    from rdkit.Chem import Descriptors, rdMolDescriptors

    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "exact_mw": 0.0,
            "is_high_mw": False,
            "is_steroid_terpene": False,
            "is_lipid": False,
            "is_flavonoid": False,
            "is_glycoside": False,
            "cho_only": False,
            "heavy_atoms": 0,
        }
    pats = _get_class_smarts()
    ha = int(mol.GetNumHeavyAtoms())
    exact_mw = float(Descriptors.ExactMolWt(mol))
    syms = {a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    cho_only = bool(syms) and syms <= {"C", "O"}

    m_sugar = mol.HasSubstructMatch(pats["sugar_ring"]) or mol.HasSubstructMatch(pats["furanose"])
    m_glyc = bool((m_sugar and mol.HasSubstructMatch(pats["glycoside_bond"])) or (m_sugar and ha >= 12))
    m_alkyl = mol.HasSubstructMatch(pats["long_alkyl"])
    m_acid_est = mol.HasSubstructMatch(pats["carboxylic_acid"]) or mol.HasSubstructMatch(pats["ester"])
    m_phos = mol.HasSubstructMatch(pats["phosphate"])
    is_lipid = bool((m_alkyl and (m_acid_est or m_phos or cho_only)) or (m_phos and ha >= 20))

    m_steroid = mol.HasSubstructMatch(pats["steroid_core"])
    n_aliph_rings = int(rdMolDescriptors.CalcNumAliphaticRings(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    is_steroid_terpene = bool(
        m_steroid or (cho_only and n_aliph_rings >= 2 and fsp3 >= 0.65 and not m_sugar)
    )
    n_phenols = len(mol.GetSubstructMatches(pats["phenol"]))
    is_flavonoid = bool(
        mol.HasSubstructMatch(pats["chromone_flavone"])
        or mol.HasSubstructMatch(pats["chroman_flavan"])
        or n_phenols >= 2
    )
    return {
        "exact_mw": exact_mw,
        "is_high_mw": bool(exact_mw >= HIGH_MW_THRESHOLD),
        "is_steroid_terpene": is_steroid_terpene,
        "is_lipid": is_lipid,
        "is_flavonoid": is_flavonoid,
        "is_glycoside": m_glyc,
        "cho_only": cho_only,
        "heavy_atoms": ha,
    }


def inspect_smiles_v3(smiles: str) -> dict:
    """Strict GLACIER v3 structure validation: isotope rejection, `simulable_smiles`, plain + tautomer IK14, and classes."""
    from rdkit import Chem, RDLogger

    from pipeline.glacier._chem import form_from_smi
    from pipeline.glacier.timstof import simulable_smiles

    RDLogger.DisableLog("rdApp.*")
    bad = {
        "ok": False,
        "reason": "invalid",
        "glacier_smiles": None,
        "formula": None,
        "rdkit_ik14": None,
        "tautomer_ik14": None,
        "formal_charge": 0,
        "exact_mw": 0.0,
        "is_high_mw": False,
        "cho_only": False,
        "is_glycoside": False,
        "is_steroid_terpene": False,
        "is_lipid": False,
        "is_flavonoid": False,
        "heavy_atoms": 0,
    }
    if not isinstance(smiles, str) or not smiles.strip():
        return bad
    raw_mol = Chem.MolFromSmiles(smiles)
    if raw_mol is None:
        return {**bad, "reason": "unparsable"}
    if has_isotope_label(raw_mol):
        return {**bad, "reason": "isotope_labeled"}
    if int(Chem.GetFormalCharge(raw_mol)) != 0:
        return {**bad, "reason": "charged", "formal_charge": int(Chem.GetFormalCharge(raw_mol))}

    gs = simulable_smiles(smiles, adduct="[M+H]+")
    if gs is None:
        return {**bad, "reason": "unsimulatable"}
    mol = Chem.MolFromSmiles(gs)
    if mol is None or mol.GetNumAtoms() == 0:
        return {**bad, "reason": "unparsable_canon"}
    if has_isotope_label(mol):
        return {**bad, "reason": "isotope_labeled"}
    charge = int(Chem.GetFormalCharge(mol))
    if charge != 0:
        return {**bad, "reason": "charged", "formal_charge": charge}

    form = form_from_smi(gs)
    rdkit_ik14 = Chem.MolToInchiKey(mol)[:14]
    taut_ik14 = tautomer_canonical_ik14(mol)
    cls = classify_structure_mol(mol)
    return {
        "ok": True,
        "reason": "ok",
        "glacier_smiles": gs,
        "formula": form,
        "rdkit_ik14": rdkit_ik14,
        "tautomer_ik14": taut_ik14,
        "formal_charge": charge,
        **cls,
    }


# ------------------------------------------------------------------------------------------------ native v3 spectral views


def full_cut_v3(
    precursor_mz: float,
    adduct: str,
    *,
    preserve_adduct_ions: bool = True,
    max_mz: float = GLACIER_UPPER_LIMIT,
) -> float:
    """Upper m/z cut for GLACIER v3 full spectral view.

    With `preserve_adduct_ions=True` (v3 default), keeps peaks up to `precursor_mz + 0.05 Da` (no `ION_LOSS`
    subtraction), preserving intact `[M-H]-` and `[F+Cl]-` fragments for negative models and intact `[M+H]+`,
    `[F+NH4]+`, `[M+Na]+`, `[M+K]+` peaks for positive models.
    """
    base = float(precursor_mz) - (0.0 if preserve_adduct_ions else ION_LOSS.get(str(adduct), 0.0))
    return min(base + FULL_ABOVE_PRECURSOR, max_mz - 1e-6)


def term_cut_v3(precursor_mz: float, adduct: str, *, preserve_adduct_ions: bool = True) -> float:
    """Upper m/z cut for GLACIER v3 fragment-region scoring (matches `simulated.peaks_of(..., strip_ion_loss=not preserve_adduct_ions)`)."""
    base = float(precursor_mz) - (0.0 if preserve_adduct_ions else ION_LOSS.get(str(adduct), 0.0))
    return base - TERM_BELOW_PRECURSOR


def full_peaks_v3(
    mz,
    it,
    precursor_mz: float,
    adduct: str,
    *,
    preserve_adduct_ions: bool = True,
    max_mz: float = GLACIER_UPPER_LIMIT,
):
    if precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0) & (mz_a > 0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    o = np.argsort(mz_a, kind="stable")
    mz_a, it_a = mz_a[o], it_a[o] / it_a.max()
    cut = full_cut_v3(float(precursor_mz), adduct, preserve_adduct_ions=preserve_adduct_ions, max_mz=max_mz)
    keep = mz_a <= cut
    mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return None
    if len(mz_a) > FULL_TOP:
        sel = np.sort(np.argsort(-it_a, kind="stable")[:FULL_TOP])
        mz_a, it_a = mz_a[sel], it_a[sel]
    w = np.sqrt(it_a)
    nw = float(np.linalg.norm(w))
    if nw <= 0.0:
        return None
    return cut, mz_a, w / nw, it_a


def term_peaks_v3(mz, it, precursor_mz: float, adduct: str, *, preserve_adduct_ions: bool = True):
    if precursor_mz is None or not np.isfinite(precursor_mz) or mz is None or len(mz) == 0:
        return None
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0) & (mz_a > 0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    o = np.argsort(mz_a, kind="stable")
    mz_a, it_a = mz_a[o], it_a[o] / it_a.max()
    cut = term_cut_v3(float(precursor_mz), adduct, preserve_adduct_ions=preserve_adduct_ions)
    keep = (it_a >= TERM_FLOOR) & (mz_a <= cut)
    mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return None
    if len(mz_a) > TERM_MEASURED_TOP:
        sel = np.sort(np.argsort(-it_a, kind="stable")[:TERM_MEASURED_TOP])
        mz_a, it_a = mz_a[sel], it_a[sel]
    w = np.sqrt(it_a)
    nw = float(np.linalg.norm(w))
    if nw <= 0.0:
        return None
    return cut, mz_a, w / nw, it_a


# ------------------------------------------------------------------------------------------------ v3 draw weights


def compute_v3_draw_weights(
    df: pd.DataFrame,
    polarity: str,
    timstof_share: float = 0.35,
    cho_weight: float = 3.5,
    steroid_terpene_weight: float = 2.5,
    lipid_weight: float = 2.0,
    high_mw_weight: float = 2.5,
    large_weight: float = 1.5,
    max_struct_mult: float = 8.0,
    np_weight: float = 1.5,
    timstof_cl_weight: float = 3.5,
    pos_non_mh_timstof_boost: float = 2.0,
    merged_weight: float = 0.65,
) -> np.ndarray:
    """Balanced per-molecule sampling weights for native multi-adduct GLACIER v3 (incl. `[M+Na]+` & `[M+K]+`)."""
    if polarity not in ("positive", "negative"):
        raise ValueError(f"polarity must be 'positive' or 'negative', got {polarity!r}")
    if len(df) == 0:
        return np.zeros(0, dtype=np.float64)

    _, mol_inv = np.unique(df["molecule_key"].astype(str).to_numpy(), return_inverse=True)
    per_mol = np.bincount(mol_inv)

    cho = df["cho_only"].to_numpy(dtype=bool) if "cho_only" in df.columns else np.zeros(len(df), dtype=bool)
    ster = (
        df["is_steroid_terpene"].to_numpy(dtype=bool)
        if "is_steroid_terpene" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    lip = df["is_lipid"].to_numpy(dtype=bool) if "is_lipid" in df.columns else np.zeros(len(df), dtype=bool)
    if "is_high_mw" in df.columns:
        hmw = df["is_high_mw"].to_numpy(dtype=bool)
    elif "exact_mw" in df.columns:
        hmw = df["exact_mw"].to_numpy(dtype=np.float64) >= HIGH_MW_THRESHOLD
    else:
        hmw = np.zeros(len(df), dtype=bool)
    large = df["heavy_atoms"].to_numpy(dtype=np.int32) > 30

    libs = df["ingest_lib"].astype(str).to_numpy()
    adducts = (
        df["adduct"].astype(str).to_numpy()
        if "adduct" in df.columns
        else np.full(len(df), "[M+H]+" if polarity == "positive" else "[M-H]-")
    )
    is_tims = libs == "enveda-180"
    is_tims_inst = (
        df["instrument_class"].astype(str).to_numpy() == "timsTOF"
        if "instrument_class" in df.columns
        else is_tims
    )
    is_np = np.isin(libs, list(NP_LIBS)) & (~is_tims)
    is_merged = df["is_merged"].to_numpy(dtype=bool) if "is_merged" in df.columns else np.zeros(len(df), dtype=bool)

    struct_mult = np.ones(len(df), dtype=np.float64)
    struct_mult *= np.where(cho, float(cho_weight), 1.0)
    struct_mult *= np.where(ster, float(steroid_terpene_weight), 1.0)
    struct_mult *= np.where(lip, float(lipid_weight), 1.0)
    struct_mult *= np.where(hmw, float(high_mw_weight), 1.0)
    struct_mult *= np.where(large & (~hmw), float(large_weight), 1.0)
    struct_mult = np.minimum(struct_mult, float(max_struct_mult))

    adduct_mult = np.ones(len(df), dtype=np.float64)
    if polarity == "positive":
        adduct_mult[adducts == "[M+Na]+"] = 2.2
        adduct_mult[adducts == "[M+K]+"] = 3.5
        adduct_mult[adducts == "[M+NH4]+"] = 2.0
        adduct_mult[adducts == "[M-H2O+H]+"] = 2.5
        adduct_mult[adducts == "[M-2H2O+H]+"] = 3.5
        if float(pos_non_mh_timstof_boost) != 1.0:
            adduct_mult[(adducts != "[M+H]+") & is_tims_inst] *= float(pos_non_mh_timstof_boost)
    else:
        adduct_mult[adducts == "[M+CH2O2-H]-"] = 1.5
        adduct_mult[adducts == "[M+Cl]-"] = 1.8
        adduct_mult[adducts == "[M-H2O-H]-"] = 5.0
        if float(timstof_cl_weight) != 1.0:
            adduct_mult[(adducts == "[M+Cl]-") & is_tims_inst] *= float(timstof_cl_weight)

    w = struct_mult * adduct_mult * np.where(is_np, float(np_weight), 1.0) * np.where(is_merged, float(merged_weight), 1.0)
    w /= np.maximum(per_mol[mol_inv], 1)

    if is_tims.any() and (~is_tims).any():
        ts = float(w[is_tims].sum())
        os_ = float(w[~is_tims].sum())
        if ts > 0.0 and os_ > 0.0:
            w[is_tims] *= float(timstof_share) / ts
            w[~is_tims] *= (1.0 - float(timstof_share)) / os_

    tot = float(w.sum())
    if not math.isfinite(tot) or tot <= 0.0:
        return np.full(len(df), 1.0 / len(df), dtype=np.float64)
    return w / tot


def resolve_vram_microbatch(
    target_effective_groups: int,
    requested_groups: int,
    requested_grad_accum: int,
    device: str,
) -> tuple[int, int, float]:
    """Choose VRAM-safe `(micro_groups, grad_accum, vram_gb)` for unfrozen GLACIER v3 across L4/A100/H100/T4."""
    import torch

    target = max(1, int(target_effective_groups))
    req_ga = max(1, int(requested_grad_accum))
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        req_g = min(target, 8) if int(requested_groups) <= 0 else max(1, int(requested_groups))
        eff_ga = max(1, int(math.ceil(target / req_g))) if req_g * req_ga < target else req_ga
        return req_g, eff_ga, 0.0
    vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    if vram_gb >= 20.0:      # L4 23 GB, A100 40/80 GB, H100 80 GB, G4 96 GB
        cap = 16
    else:                    # T4 15-16 GB
        cap = 8
    req_g = min(target, cap) if int(requested_groups) <= 0 else max(1, int(requested_groups))
    safe_g = min(req_g, cap)
    safe_ga = max(1, int(math.ceil(target / float(safe_g))))
    return safe_g, safe_ga, round(vram_gb, 1)


# ------------------------------------------------------------------------------------------------ hardened zero-leakage exclusions


def _read_non_comment_lines(path: Path) -> set[str]:
    out: set[str] = set()
    for line in path.read_text().splitlines():
        tok = line.split("#", 1)[0].strip()
        if tok:
            out.add(tok)
    return out


LOCKED_HOLDOUT_FORMULAS_FILE = RESULTS_DIR / "locked_holdout_formulas.json"


def default_v2_exclusions_paths() -> list[Path]:
    """Locate any available glacier_v2 exclusion files (shared inputs or sibling worktree)."""
    cands = [
        INPUTS / "glacier_v2" / "pos_table" / "exclusions.json",
        INPUTS / "glacier_v2" / "neg_table" / "exclusions.json",
        ROOT.parent / "mass-spec-exp-glacier-v2" / "build" / "glacier_v2" / "pos_table" / "exclusions.json",
        ROOT.parent / "mass-spec-exp-glacier-v2" / "build" / "glacier_v2" / "neg_table" / "exclusions.json",
    ]
    return [p for p in cands if p.is_file()]


def collect_all_v3_exclusions(
    polarity: str,
    *,
    frozen_dir: Path | None = None,
    eval_root: Path | None = None,
    placeholder_path: Path | None = None,
    pos_gate_dir: Path | None = None,
    neg_gate_dir: Path | None = None,
    pos_v1_table_dir: Path | None = None,
    neg_v1_table_dir: Path | None = None,
    locked_holdout_file: Path | None = None,
    allow_empty_holdouts: bool = False,
) -> tuple[set[str], set[str], dict]:
    """Hardened zero-leakage exclusion union for GLACIER v3 (`(excluded_ik14_blocks, holdout_formulas, meta)`).

    Strictly bans ALL of:
    - `legacy-pipeline/benchmark/frozen/exclude_keys.txt` and `exclude_alias_keys.txt`
    - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` properly resolved via `load_protected()`
    - ALL 6 evaluation datasets (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`,
      `gnps_timstof_stress`, `casmi2022_transfer`, `casmi2017`) answer keys (`metric_key` & `plain_ik14`, NEVER reads CASMI spectra!)
    - Global `identity_registry.parquet` (connects tautomer/isotope/alias components across evaluation & protected groups)
    - `placeholder_answers.parquet` (plain + normalized + organizer-canonical + RDKit tautomer-canonical IK14)
    - BOTH locked positive & negative Gate molecule sets (when present)
    - UNION of locked positive (836) + negative (591) Gate holdout formulas (1,401 unique formulas) persisted in
      `pipeline/results/glacier_v3/locked_holdout_formulas.json` (+ any v1/v2 table holdouts). Fails closed if empty!
    """
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger

    from clean.chem import normalize as chem_normalize
    from pipeline.evaluation import catalog
    from pipeline.evaluation.identity import load_protected
    from pipeline.evaluation.organizer_identity import canonicalize_smiles_to_ik14

    RDLogger.DisableLog("rdApp.*")
    frozen = Path(frozen_dir) if frozen_dir is not None else FROZEN
    ph_path = Path(placeholder_path) if placeholder_path is not None else PLACEHOLDER

    excluded: set[str] = set()
    holdout_formulas: set[str] = set()
    sources: dict[str, dict] = {}

    for fn in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        fp = frozen / fn
        if not fp.is_file():
            raise FileNotFoundError(f"missing frozen exclusion file: {fp}")
        vals = {v[:14] for v in _read_non_comment_lines(fp) if v}
        excluded.update(vals)
        sources[fn] = {"path": str(fp), "keys": len(vals)}

    # 1. Held-out list final_slice_t1.txt (contains b1_* IDs resolved to protected primary + alias keys!)
    prot = load_protected(frozen)
    prot_keys = {str(k).strip()[:14] for k in prot.get("keys", set()) if isinstance(k, str) and str(k).strip()}
    excluded.update(prot_keys)
    sources["final_slice_t1.txt"] = {"path": str(frozen / "final_slice_t1.txt"), "keys": len(prot_keys)}

    # 2. ALL 6 evaluation datasets (answer keys ONLY; never reads CASMI spectra!)
    root = eval_root if eval_root is not None else catalog.BUILD
    ix = catalog.index(root)
    for ds_id in sorted(ix["datasets"]):
        ans = catalog.answers(ds_id, root)
        vals: set[str] = set()
        for col in ("metric_key", "plain_ik14"):
            if col in ans.columns:
                vals.update(str(v).strip()[:14] for v in ans[col].dropna().tolist() if str(v).strip())
        excluded.update(vals)
        sources[f"eval:{ds_id}"] = {"keys": len(vals)}

    # 3. Global identity registry (tautomer/isotope/alias components across all evaluation & protected groups)
    global_dir = Path(ix["global_dir"]) if ix.get("global_dir") else None
    if global_dir is not None:
        id_reg_p = global_dir / "identity_registry.parquet"
        if id_reg_p.is_file():
            reg_keys = {
                str(k).strip()[:14]
                for k in pq.read_table(id_reg_p, columns=["key"]).column("key").to_pylist()
                if isinstance(k, str) and str(k).strip()
            }
            excluded.update(reg_keys)
            sources["identity_registry.parquet"] = {"path": str(id_reg_p), "keys": len(reg_keys)}

    # 4. Placeholder answers (all canonicalizations incl. tautomer-canonical IK14)
    if ph_path is not None and ph_path.is_file():
        ph_tbl = pq.read_table(ph_path, columns=["smiles"])
        ph_keys: set[str] = set()
        for s in ph_tbl.column("smiles").to_pylist():
            if not isinstance(s, str) or not s.strip():
                continue
            n = chem_normalize(s)
            if n is not None:
                for col in ("molecule_key", "inchikey14"):
                    if n.get(col):
                        ph_keys.add(str(n[col])[:14])
            try:
                oik = canonicalize_smiles_to_ik14(s)
                if oik:
                    ph_keys.add(str(oik)[:14])
            except Exception:  # noqa: BLE001
                pass
            m = Chem.MolFromSmiles(s)
            if m is not None:
                ph_keys.add(tautomer_canonical_ik14(m))
        excluded.update(ph_keys)
        sources["placeholder_answers.parquet"] = {"path": str(ph_path), "keys": len(ph_keys)}

    # 5. BOTH locked positive & negative Gate molecule sets (when present)
    pos_gate = pos_gate_dir if pos_gate_dir is not None else default_pos_gate_dir()
    neg_gate = neg_gate_dir if neg_gate_dir is not None else default_neg_gate_dir()
    for label, gdir in (("pos_gate", pos_gate), ("neg_gate", neg_gate)):
        if gdir is None or not (Path(gdir) / "molecules.parquet").exists():
            continue
        gm = pd.read_parquet(Path(gdir) / "molecules.parquet")
        gkeys: set[str] = set()
        for col in ("molecule_key", "inchikey14"):
            if col in gm.columns:
                gkeys.update(str(v).strip()[:14] for v in gm[col].dropna().tolist() if str(v).strip())
        if "glacier_smiles" in gm.columns:
            for s in gm["glacier_smiles"].dropna().astype(str).unique():
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    gkeys.add(tautomer_canonical_ik14(m))
        excluded.update(gkeys)
        sources[label] = {"path": str(Path(gdir) / "molecules.parquet"), "keys": len(gkeys)}

    # 6. Locked holdout formulas: ALWAYS union BOTH polarities' locked Gate holdout formulas!
    #    Read persisted `locked_holdout_formulas.json` first (pruning-proof!), plus any v1/v2 exclusion files.
    _formula_keys = (
        "union_holdout_formulas",
        "pos_holdout_formulas",
        "neg_holdout_formulas",
        "holdout_formulas_list",
        "holdout_formulas",
        "group_a_formulas",
        "group_a_cho_formulas",
        "neg_group_a_formulas",
        "neg_group_a_cho_formulas",
    )

    def _absorb_formula_doc(doc: dict) -> int:
        before = len(holdout_formulas)
        for k in _formula_keys:
            vals = doc.get(k)
            if isinstance(vals, list):
                holdout_formulas.update(str(f).strip() for f in vals if str(f).strip())
        return len(holdout_formulas) - before

    lf_path = Path(locked_holdout_file) if locked_holdout_file is not None else LOCKED_HOLDOUT_FORMULAS_FILE
    if lf_path.is_file():
        lf_doc = json.loads(lf_path.read_text())
        _absorb_formula_doc(lf_doc)
        sources["locked_holdout_formulas.json"] = {
            "path": str(lf_path),
            "pos_formulas": int(lf_doc.get("pos_count", len(lf_doc.get("pos_holdout_formulas", [])))),
            "neg_formulas": int(lf_doc.get("neg_count", len(lf_doc.get("neg_holdout_formulas", [])))),
            "union_formulas": len(holdout_formulas),
        }

    for v2_ex in default_v2_exclusions_paths():
        try:
            _absorb_formula_doc(json.loads(v2_ex.read_text()))
        except Exception:  # noqa: BLE001
            pass

    pos_v1 = pos_v1_table_dir if pos_v1_table_dir is not None else default_pos_table_dir_v1()
    neg_v1 = neg_v1_table_dir if neg_v1_table_dir is not None else default_neg_table_dir_v1()
    for lbl, v1_tdir in (("pos_v1_holdouts", pos_v1), ("neg_v1_holdouts", neg_v1)):
        if v1_tdir is None:
            continue
        v1_tdir = Path(v1_tdir)
        hm_p = v1_tdir / "holdout_molecules.parquet"
        if hm_p.exists():
            hm = pd.read_parquet(hm_p, columns=["molecule_key", "inchikey14", "glacier_formula"])
            hkeys: set[str] = set()
            for col in ("molecule_key", "inchikey14"):
                hkeys.update(str(v).strip()[:14] for v in hm[col].dropna().tolist() if str(v).strip())
            excluded.update(hkeys)
            holdout_formulas.update(hm["glacier_formula"].dropna().astype(str).tolist())
            sources[lbl] = {"path": str(hm_p), "keys": len(hkeys), "formulas": int(hm["glacier_formula"].nunique())}
        ex_p = v1_tdir / "exclusions.json"
        if ex_p.exists():
            _absorb_formula_doc(json.loads(ex_p.read_text()))

    if not allow_empty_holdouts and len(holdout_formulas) == 0:
        raise RuntimeError(
            f"GLACIER v3 ZERO-LEAKAGE GUARD FAILED: holdout_formulas is empty! "
            f"Expected locked holdout formulas in {lf_path} or v1/v2 exclusions."
        )

    meta = {
        "polarity": polarity,
        "total_excluded_blocks": len(excluded),
        "holdout_formulas": len(holdout_formulas),
        "sources": sources,
    }
    return excluded, holdout_formulas, meta


def _rdkit_plain_and_taut_ik14_set(smiles_iter) -> tuple[set[str], int]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    n_iso = 0
    for s in smiles_iter:
        if not isinstance(s, str) or not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        if has_isotope_label(m):
            n_iso += 1
        ik = Chem.MolToInchiKey(m)
        if ik:
            out.add(ik[:14])
        out.add(tautomer_canonical_ik14(m))
    return out, n_iso


def audit_glacier_v3_leakage(
    table_dir: Path,
    rivals_dir: Path | None,
    polarity: str,
    *,
    pos_gate_dir: Path | None = None,
    neg_gate_dir: Path | None = None,
    recompute_rdkit_ik14: bool = True,
) -> dict[str, int]:
    """Hardened GLACIER v3 zero-leakage audit: checks plain IK14, tautomer-canonical IK14, isotopes, splits, and rivals.

    Raises RuntimeError if ANY overlap or violation count is nonzero.
    """
    excluded, holdout_formulas, _ = collect_all_v3_exclusions(
        polarity, pos_gate_dir=pos_gate_dir, neg_gate_dir=neg_gate_dir
    )
    table_dir = Path(table_dir)
    want_cols = ["split", "molecule_key", "inchikey14", "glacier_smiles", "glacier_formula", "fold"]
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(table_dir / "spectra.parquet").names)
    for opt in ("rdkit_inchikey14", "tautomer_inchikey14"):
        if opt in avail:
            want_cols.append(opt)
    df = pd.read_parquet(table_dir / "spectra.parquet", columns=want_cols)
    if (table_dir / "exclusions.json").exists():
        ex_doc = json.loads((table_dir / "exclusions.json").read_text())
        for k in (
            "holdout_formulas_list",
            "holdout_formulas",
            "union_holdout_formulas",
            "group_a_formulas",
            "group_a_cho_formulas",
            "neg_group_a_formulas",
            "neg_group_a_cho_formulas",
        ):
            if isinstance(ex_doc.get(k), list):
                holdout_formulas.update(str(f) for f in ex_doc[k])

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]

    def _block_union(sub: pd.DataFrame) -> set[str]:
        s: set[str] = set()
        for col in ("molecule_key", "inchikey14", "rdkit_inchikey14", "tautomer_inchikey14"):
            if col in sub.columns:
                s.update(sub[col].dropna().astype(str).str.slice(0, 14).tolist())
        return s

    pos_blocks = _block_union(df)
    tr_blocks = _block_union(tr)
    va_blocks = _block_union(va)
    tr_forms = set(tr["glacier_formula"].dropna().astype(str))
    va_forms = set(va["glacier_formula"].dropna().astype(str))

    audit: dict[str, int] = {
        "unexpected_splits": int((~df["split"].isin(["train", "val"])).sum()),
        "positives_vs_excluded_overlap": len(pos_blocks & excluded),
        "train_vs_val_block_overlap": len(tr_blocks & va_blocks),
        "train_vs_val_formula_overlap": len(tr_forms & va_forms),
        "train_vs_holdout_formula_overlap": len(tr_forms & holdout_formulas),
        "val_vs_holdout_formula_overlap": len(va_forms & holdout_formulas),
    }

    fold_forms = [set(tr.loc[tr["fold"] == f, "glacier_formula"].dropna().astype(str)) for f in range(5)]
    fold_ov = 0
    for i in range(5):
        for j in range(i + 1, 5):
            fold_ov += len(fold_forms[i] & fold_forms[j])
    audit["train_fold_formula_overlap"] = int(fold_ov)

    if recompute_rdkit_ik14:
        uniq_pos_smi = df["glacier_smiles"].dropna().astype(str).unique().tolist()
        if len(uniq_pos_smi) <= 20000:
            pos_rdkit_ik, n_iso_pos = _rdkit_plain_and_taut_ik14_set(uniq_pos_smi)
        else:
            from multiprocessing import get_context

            n_p = min(24, max(1, (len(uniq_pos_smi) + 9999) // 10000))
            chunks = [uniq_pos_smi[i : i + 10000] for i in range(0, len(uniq_pos_smi), 10000)]
            pos_rdkit_ik, n_iso_pos = set(), 0
            with get_context("spawn").Pool(n_p) as pool_mp:
                for part_ik, part_iso in pool_mp.imap_unordered(_rdkit_plain_and_taut_ik14_set, chunks):
                    pos_rdkit_ik |= part_ik
                    n_iso_pos += part_iso
        audit["positives_rdkit_and_tautomer_vs_excluded_overlap"] = len(pos_rdkit_ik & excluded)
        audit["positives_isotope_labeled"] = int(n_iso_pos)

    if rivals_dir is not None:
        rivals_dir = Path(rivals_dir)
        pool_cols = ["rival_id", "key", "inchikey14", "glacier_smiles"]
        if "tautomer_inchikey14" in pq.read_schema(rivals_dir / "rival_pool.parquet").names:
            pool_cols.append("tautomer_inchikey14")
        pool = pd.read_parquet(rivals_dir / "rival_pool.parquet", columns=pool_cols)
        tr_r = pd.read_parquet(rivals_dir / "train_rivals.parquet", columns=["molecule_key", "rival_id"])
        va_r = pd.read_parquet(rivals_dir / "val_rivals.parquet", columns=["molecule_key", "rival_id"])

        id_to_key = dict(zip(pool["rival_id"].to_numpy(), pool["key"].astype(str).str.slice(0, 14)))
        id_to_ik = dict(zip(pool["rival_id"].to_numpy(), pool["inchikey14"].astype(str).str.slice(0, 14)))
        id_to_smi = dict(zip(pool["rival_id"].to_numpy(), pool["glacier_smiles"].astype(str)))
        has_pool_tik = "tautomer_inchikey14" in pool.columns
        id_to_tik = (
            dict(zip(pool["rival_id"].to_numpy(), pool["tautomer_inchikey14"].astype(str).str.slice(0, 14)))
            if has_pool_tik
            else id_to_ik
        )

        pool_blocks = set(pool["key"].astype(str).str.slice(0, 14)) | set(pool["inchikey14"].astype(str).str.slice(0, 14))
        if has_pool_tik:
            pool_blocks |= set(pool["tautomer_inchikey14"].dropna().astype(str).str.slice(0, 14))
        audit["rival_pool_vs_excluded_overlap"] = len(pool_blocks & excluded)

        pos_ik_map = dict(zip(df["molecule_key"].astype(str), df["inchikey14"].astype(str).str.slice(0, 14)))
        pos_tik_map = (
            dict(zip(df["molecule_key"].astype(str), df["tautomer_inchikey14"].astype(str).str.slice(0, 14)))
            if "tautomer_inchikey14" in df.columns
            else pos_ik_map
        )
        pos_gs_map = dict(zip(df["molecule_key"].astype(str), df["glacier_smiles"].astype(str)))

        for tag, rdf in (("train", tr_r), ("val", va_r)):
            if len(rdf) == 0:
                audit[f"{tag}_rivals_self_matches"] = 0
                continue
            r_k = rdf["rival_id"].map(id_to_key)
            r_ik = rdf["rival_id"].map(id_to_ik)
            r_tik = rdf["rival_id"].map(id_to_tik)
            r_sm = rdf["rival_id"].map(id_to_smi)
            m_k = rdf["molecule_key"].astype(str).str.slice(0, 14)
            m_ik = rdf["molecule_key"].astype(str).map(pos_ik_map)
            m_tik = rdf["molecule_key"].astype(str).map(pos_tik_map)
            m_sm = rdf["molecule_key"].astype(str).map(pos_gs_map)
            audit[f"{tag}_rivals_self_matches"] = int(
                ((r_k == m_k) | (r_ik == m_ik) | (r_tik == m_tik) | (r_sm == m_sm)).sum()
            )

        if recompute_rdkit_ik14:
            pool_smis = pool["glacier_smiles"].dropna().astype(str).unique().tolist()
            if len(pool_smis) <= 20000:
                riv_rdkit_ik, n_iso_riv = _rdkit_plain_and_taut_ik14_set(pool_smis)
            else:
                from multiprocessing import get_context

                n_p = min(24, max(1, (len(pool_smis) + 9999) // 10000))
                chunks = [pool_smis[i : i + 10000] for i in range(0, len(pool_smis), 10000)]
                riv_rdkit_ik, n_iso_riv = set(), 0
                with get_context("spawn").Pool(n_p) as pool_mp:
                    for part_ik, part_iso in pool_mp.imap_unordered(_rdkit_plain_and_taut_ik14_set, chunks):
                        riv_rdkit_ik |= part_ik
                        n_iso_riv += part_iso
            audit["rival_pool_rdkit_and_tautomer_vs_excluded_overlap"] = len(riv_rdkit_ik & excluded)
            audit["rival_pool_isotope_labeled"] = int(n_iso_riv)

    bad = {k: v for k, v in audit.items() if v != 0}
    if bad:
        raise RuntimeError(f"GLACIER v3 ZERO-LEAKAGE AUDIT FAILED ({polarity}): {bad}")
    return audit


def audit_combined_adduct_counts(combined_path: Path | None = None) -> dict:
    """Fast, read-only audit of exact raw, clean, and post-zero-leakage counts per adduct in `combined.parquet`."""
    import pyarrow.parquet as pq

    sim_scripts = str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts")
    if sim_scripts not in sys.path:
        sys.path.insert(0, sim_scripts)
    import common as POS_C  # noqa: E402

    comb = Path(combined_path) if combined_path is not None else COMBINED
    excl_pos, hold_pos, meta_pos = collect_all_v3_exclusions("positive")
    excl_neg, hold_neg, meta_neg = collect_all_v3_exclusions("negative")

    all_ads = POS_V3_ADDUCTS + NEG_V3_ADDUCTS
    cols = [
        "adduct",
        "instrument_class",
        "activation",
        "label_flags",
        "collision_energy_ev",
        "molecule_key",
        "inchikey14",
        "molecular_formula",
    ]
    tbl = pq.read_table(comb, columns=cols, filters=[("adduct", "in", list(all_ads))])
    df = tbl.to_pandas()

    bad = df["label_flags"].map(POS_C.has_bad_flag).to_numpy()
    ok_inst = df["instrument_class"].isin(ALLOWED_INSTRUMENTS).to_numpy()
    ok_act = df["activation"].isin(("CID", "HCD")).to_numpy()
    clean_mask = (~bad) & ok_inst & ok_act

    parsed_e = [POS_C.parse_valid_energies(e) for e in df["collision_energy_ev"].tolist()]
    elens = np.array([len(e) for e in parsed_e], dtype=np.int32)
    is_1ce = elens == 1
    is_mce = elens >= 2
    is_tims = (df["instrument_class"] == "timsTOF").to_numpy()

    mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
    ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
    form = df["molecular_formula"].astype(str)

    out_ads: dict[str, dict] = {}
    for ad in all_ads:
        is_pos = ad in POS_V3_ADDUCT_SET
        excl = excl_pos if is_pos else excl_neg
        hform = hold_pos if is_pos else hold_neg
        m_ad = (df["adduct"] == ad).to_numpy()
        m_clean = m_ad & clean_mask
        m_excl = mk14.isin(excl).to_numpy() | ik14.isin(excl).to_numpy() | form.isin(hform).to_numpy()
        m_zl = m_clean & (~m_excl)
        m_zl_1ce = m_zl & is_1ce
        m_zl_mce = m_zl & is_mce
        m_zl_1ce_mce = m_zl & (is_1ce | is_mce)
        m_zl_tims_1ce = m_zl_1ce & is_tims
        m_zl_tims_all = m_zl_1ce_mce & is_tims
        out_ads[ad] = {
            "polarity": "positive" if is_pos else "negative",
            "raw_rows": int(m_ad.sum()),
            "raw_mols": int(df.loc[m_ad, "molecule_key"].nunique()),
            "clean_1ce_rows": int((m_clean & is_1ce).sum()),
            "clean_1ce_mols": int(df.loc[m_clean & is_1ce, "molecule_key"].nunique()),
            "clean_mce_rows": int((m_clean & is_mce).sum()),
            "clean_no_ce_rows": int((m_clean & (elens == 0)).sum()),
            "zl_1ce_rows": int(m_zl_1ce.sum()),
            "zl_1ce_mols": int(df.loc[m_zl_1ce, "molecule_key"].nunique()),
            "zl_mce_rows": int(m_zl_mce.sum()),
            "zl_1ce_plus_mce_rows": int(m_zl_1ce_mce.sum()),
            "zl_1ce_plus_mce_mols": int(df.loc[m_zl_1ce_mce, "molecule_key"].nunique()),
            "zl_timstof_1ce_rows": int(m_zl_tims_1ce.sum()),
            "zl_timstof_1ce_mols": int(df.loc[m_zl_tims_1ce, "molecule_key"].nunique()),
            "zl_timstof_1ce_plus_mce_rows": int(m_zl_tims_all.sum()),
            "zl_timstof_1ce_plus_mce_mols": int(df.loc[m_zl_tims_all, "molecule_key"].nunique()),
        }

    return {
        "combined_path": str(comb),
        "exclusions_pos": {k: v for k, v in meta_pos.items() if k != "sources"},
        "exclusions_neg": {k: v for k, v in meta_neg.items() if k != "sources"},
        "sources_pos": meta_pos["sources"],
        "sources_neg": meta_neg["sources"],
        "adducts": out_ads,
    }


if __name__ == "__main__":
    print(json.dumps(audit_combined_adduct_counts(), indent=2))
