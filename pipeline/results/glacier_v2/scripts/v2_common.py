"""Shared paths, RDKit chemical-class tagging, draw weights, VRAM scaling, and zero-leakage auditing for GLACIER v2."""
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

BUILD = OUT / "glacier_v2"
POS_TABLE_DIR = BUILD / "pos_table"
NEG_TABLE_DIR = BUILD / "neg_table"
POS_LABELS_DIR = BUILD / "pos_labels"
NEG_LABELS_DIR = BUILD / "neg_labels"
POS_RIVALS_DIR = BUILD / "pos_rivals"
NEG_RIVALS_DIR = BUILD / "neg_rivals"
POS_STAGE2_DIR = BUILD / "pos_stage2"
POS_STAGE3_DIR = BUILD / "pos_stage3"
NEG_STAGE1_DIR = BUILD / "neg_stage1"
NEG_STAGE2_DIR = BUILD / "neg_stage2"
NEG_STAGE3_DIR = BUILD / "neg_stage3"
DOWNSTREAM_DIR = BUILD / "downstream"
COLAB_DIR = BUILD / "colab"
RESULTS_DIR = ROOT / "pipeline" / "results" / "glacier_v2"

# Shared read-only inputs (main checkout)
COMBINED = INPUTS / "clean" / "combined.parquet"
ISOMER_INDEX = INPUTS / "formula_to_isomer" / "index"
POOL = INPUTS / "pool" / "pool.parquet"
PLACEHOLDER = INPUTS / "predict" / "placeholder_answers.parquet"
ALL_MOLECULES = INPUTS / "answers_at_places_2_to_25" / "dataset" / "all_molecules.parquet"
GLACIER_CKPT = INPUTS / "glacier" / "glacier_msg.ckpt"
SHIPPED_POS_CKPT = INPUTS / "glacier" / "s3_arm3.pt"
SHIPPED_NEG_CKPT = INPUTS / "glacier" / "s2_neg.pt"
FROZEN = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

# Adduct families and spectral constants (exact parity with pipeline/isomer_rank/simulated.py)
PROTON = 1.007276
NH4 = 18.033823
CL = 34.969402
HCOOH = 46.005479
H2O = 18.010565

POS_ADDUCTS: tuple[str, ...] = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+")
POS_ADDUCT_SET = frozenset(POS_ADDUCTS)
NEG_ADDUCTS: tuple[str, ...] = ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-")
NEG_ADDUCT_SET = frozenset(NEG_ADDUCTS)

POS_LOSSES: tuple[str, ...] = ("H2O", "2H2O")
NEG_LOSSES: tuple[str, ...] = ("H2O", "2H2O", "CO2", "CO")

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
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")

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

HIGH_MW_THRESHOLD = 500.0


def default_sibling_path(rel_worktree: str, *parts: str) -> Path | None:
    """Resolve an existing read-only path in shared INPUTS or a sibling worktree (never creates symlinks)."""
    shared = INPUTS.joinpath(*parts)
    if shared.exists():
        return shared
    sib = ROOT.parent.joinpath(rel_worktree, "build", *parts)
    if sib.exists():
        return sib
    return None


def default_pos_gate_dir() -> Path | None:
    return default_sibling_path("mass-spec-exp-simulator-timstof", "simulator_timstof", "gate")


def default_pos_table_dir_v1() -> Path | None:
    return default_sibling_path("mass-spec-exp-simulator-timstof", "simulator_timstof", "table")


def default_pos_s2_init() -> Path:
    local_copy = BUILD / "init" / "s2_arm3_best.pt"
    if local_copy.exists():
        return local_copy
    cand = default_sibling_path("mass-spec-exp-simulator-timstof", "simulator_timstof", "stage2", "s2_arm3", "best.pt")
    if cand is not None:
        return cand
    if SHIPPED_POS_CKPT.exists():
        return SHIPPED_POS_CKPT
    return GLACIER_CKPT


def default_pos_rivals_v1() -> Path | None:
    return default_sibling_path("mass-spec-exp-glacier-stage3", "glacier_stage3", "rivals")


def default_neg_gate_dir() -> Path | None:
    return default_sibling_path("mass-spec-exp-glacier-neg", "glacier_neg", "gate")


def default_neg_table_dir_v1() -> Path | None:
    return default_sibling_path("mass-spec-exp-glacier-neg", "glacier_neg", "table")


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


# ------------------------------------------------------------------------------------------------ RDKit chemical classes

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


def _get_class_smarts() -> dict[str, object]:
    global _CLASS_SMARTS_PAT
    if _CLASS_SMARTS_PAT is None:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        _CLASS_SMARTS_PAT = {k: Chem.MolFromSmarts(v) for k, v in _CLASS_SMARTS_RAW.items()}
    return _CLASS_SMARTS_PAT


def classify_structure(smiles: str) -> dict[str, object]:
    """Pure-RDKit zero-leakage chemical class and exact-MW tagging aligned with the gap audit.

    Uses only the input molecular graph (SMILES); reads zero labels or external tables.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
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


# ------------------------------------------------------------------------------------------------ spectral views


def compared_precursor_mz(precursor_mz: float, adduct: str) -> float:
    """Reference compared ion m/z: [M+H]+ for [M+H]+/[M+NH4]+, [M-H]- for [M-H]-/formate/Cl, else precursor_mz."""
    return float(precursor_mz) - ION_LOSS.get(str(adduct), 0.0)


def full_cut_for_adduct(precursor_mz: float, adduct: str, max_mz: float = GLACIER_UPPER_LIMIT) -> float:
    """Full cleaned upper m/z cut (strips NH3 for [M+NH4]+ and HCOOH/HCl for formate/Cl)."""
    return min(compared_precursor_mz(precursor_mz, adduct) + FULL_ABOVE_PRECURSOR, max_mz - 1e-6)


def term_cut_for_adduct(precursor_mz: float, adduct: str) -> float:
    """Ranking-term fragment-region upper m/z cut (exact match to pipeline/isomer_rank/simulated.py)."""
    return compared_precursor_mz(precursor_mz, adduct) - TERM_BELOW_PRECURSOR


def full_peaks_for_adduct(mz, it, precursor_mz: float, adduct: str, max_mz: float = GLACIER_UPPER_LIMIT):
    """Unified full cleaned spectral view across all supported positive & negative adducts."""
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
    cut = full_cut_for_adduct(float(precursor_mz), adduct, max_mz=max_mz)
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


def term_peaks_for_adduct(mz, it, precursor_mz: float, adduct: str):
    """Unified fragment-region spectral view (exact match to simulated.py's peaks_of for pos & neg)."""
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
    cut = term_cut_for_adduct(float(precursor_mz), adduct)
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


# ------------------------------------------------------------------------------------------------ v2 draw weights


def compute_v2_draw_weights(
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
) -> np.ndarray:
    """Balanced per-molecule sampling weights targeting measured GLACIER v1 blind spots with capped structural boost.

    Targets:
    - Steroids & Terpenoids (`is_steroid_terpene`)
    - Lipids & Fatty Acids (`is_lipid`)
    - High-MW (`exact_mw >= 500 Da`) and large (`heavy_atoms > 30`) natural products
    - C,H,O-only natural products (`cho_only`)
    - Positive non-`[M+H]+` H-family adducts (`[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`) and negative adducts
      (`[M+CH2O2-H]-`, `[M+Cl]-` with extra timsTOF `[M+Cl]-` boost, `[M-H2O-H]-`)
    """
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
    adducts = df["adduct"].astype(str).to_numpy() if "adduct" in df.columns else np.full(len(df), "[M+H]+" if polarity == "positive" else "[M-H]-")
    is_tims = libs == "enveda-180"
    is_tims_inst = (
        df["instrument_class"].astype(str).to_numpy() == "timsTOF"
        if "instrument_class" in df.columns
        else is_tims
    )
    is_np = np.isin(libs, list(NP_LIBS)) & (~is_tims)

    struct_mult = np.ones(len(df), dtype=np.float64)
    struct_mult *= np.where(cho, float(cho_weight), 1.0)
    struct_mult *= np.where(ster, float(steroid_terpene_weight), 1.0)
    struct_mult *= np.where(lip, float(lipid_weight), 1.0)
    struct_mult *= np.where(hmw, float(high_mw_weight), 1.0)
    struct_mult *= np.where(large & (~hmw), float(large_weight), 1.0)
    struct_mult = np.minimum(struct_mult, float(max_struct_mult))

    adduct_mult = np.ones(len(df), dtype=np.float64)
    if polarity == "positive":
        adduct_mult[adducts == "[M+NH4]+"] = 1.8
        adduct_mult[adducts == "[M-H2O+H]+"] = 2.5
        adduct_mult[adducts == "[M-2H2O+H]+"] = 3.5
        if float(pos_non_mh_timstof_boost) != 1.0:
            adduct_mult[(adducts != "[M+H]+") & is_tims_inst] *= float(pos_non_mh_timstof_boost)
    else:
        adduct_mult[adducts == "[M+CH2O2-H]-"] = 1.25
        adduct_mult[adducts == "[M+Cl]-"] = 1.4
        adduct_mult[adducts == "[M-H2O-H]-"] = 5.0
        if float(timstof_cl_weight) != 1.0:
            adduct_mult[(adducts == "[M+Cl]-") & is_tims_inst] *= float(timstof_cl_weight)

    w = struct_mult * adduct_mult * np.where(is_np, float(np_weight), 1.0)
    w /= np.maximum(per_mol[mol_inv], 1)

    # Cap/balance enveda-180 share while preserving intra-pool relative weights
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


# ------------------------------------------------------------------------------------------------ VRAM-aware microbatching


def resolve_vram_microbatch(
    target_effective_batch: int,
    requested_batch: int,
    requested_grad_accum: int,
    device: str,
    stage: str = "stage2",
) -> tuple[int, int, float]:
    """Choose safe `(microbatch, grad_accum, vram_gb)` preserving `target_effective_batch` across H100/G4/A100/L4/T4."""
    import torch

    req_b = max(1, int(requested_batch))
    req_ga = max(1, int(requested_grad_accum))
    target = max(1, int(target_effective_batch))

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        eff_ga = max(1, int(math.ceil(target / req_b))) if req_b * req_ga < target else req_ga
        return req_b, eff_ga, 0.0

    vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    # Safe per-GPU microbatch caps tuned for Graphormer + 200-slot fragmentation up to 100 heavy atoms
    if stage == "stage3":
        # Units are contrastive groups (each group = 1 + 7 = 8 spectra)
        if vram_gb >= 72.0:      # H100 (80 GB) / G4 Blackwell (96 GB)
            cap = 16
        elif vram_gb >= 36.0:    # A100 (40 GB)
            cap = 12
        elif vram_gb >= 20.0:    # L4 (24 GB)
            cap = 8
        else:                    # T4 (16 GB)
            cap = 4
    else:
        # Stage 1 / Stage 2 units are spectra
        if vram_gb >= 72.0:      # H100 / G4 Blackwell
            cap = 128 if stage == "stage1" else 96
        elif vram_gb >= 36.0:    # A100 (40 GB)
            cap = 64
        elif vram_gb >= 20.0:    # L4 (24 GB)
            cap = 32
        else:                    # T4 (16 GB)
            cap = 16

    safe_b = min(req_b, cap)
    safe_ga = max(1, int(math.ceil(target / float(safe_b))))
    return safe_b, safe_ga, round(vram_gb, 1)


# ------------------------------------------------------------------------------------------------ strict exclusions & audit


def collect_all_v2_exclusions(
    polarity: str,
    pos_gate_dir: Path | None = None,
    neg_gate_dir: Path | None = None,
    pos_v1_table_dir: Path | None = None,
    neg_v1_table_dir: Path | None = None,
) -> tuple[set[str], set[str], dict]:
    """Collect the complete union of forbidden 14-char blocks and locked Gate holdout formulas.

    Always bans:
    - `legacy-pipeline/benchmark/frozen/exclude_keys.txt` and `exclude_alias_keys.txt`
    - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` (resolved keys + aliases)
    - `CASMI 2022 transfer` and `CASMI 2017` answer keys (NEVER reads CASMI spectra!)
    - `external_check` fold rows across all 4 development datasets
    - ALL never-seen development evaluation answers (`all_molecules.parquet`, `trained_on == False`)
    - `placeholder_answers.parquet` (400 molecules)
    - Locked Gate molecules (both positive and negative gates if present)
    - Locked holdout formulas for the requested polarity (`group_a`/`group_a_cho` or `neg_group_a`/`neg_group_a_cho`)
    """
    sim_scripts = str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts")
    if sim_scripts not in sys.path:
        sys.path.insert(0, sim_scripts)
    import build_table as POS_BT  # noqa: E402

    excluded, base_meta = POS_BT.load_all_exclusions()
    extra_sources: dict[str, dict] = {}
    holdout_formulas: set[str] = set()

    pos_gate = pos_gate_dir if pos_gate_dir is not None else default_pos_gate_dir()
    neg_gate = neg_gate_dir if neg_gate_dir is not None else default_neg_gate_dir()
    pos_v1 = pos_v1_table_dir if pos_v1_table_dir is not None else default_pos_table_dir_v1()
    neg_v1 = neg_v1_table_dir if neg_v1_table_dir is not None else default_neg_table_dir_v1()

    # Load Gate molecule keys from locked positive/negative gates so v2 stays strictly zero-leakage on locked Gates too!
    for label, gdir in (("pos_gate", pos_gate), ("neg_gate", neg_gate)):
        if gdir is None or not (Path(gdir) / "molecules.parquet").exists():
            continue
        gm = pd.read_parquet(Path(gdir) / "molecules.parquet", columns=["molecule_key", "inchikey14"])
        gkeys: set[str] = set()
        for col in ("molecule_key", "inchikey14"):
            for v in gm[col].dropna():
                s = str(v).strip()
                if s:
                    gkeys.add(s[:14])
        # Always ban the same polarity's Gate molecules; also ban cross-polarity Group B/C/D dev molecules (already in base_meta)
        if (polarity == "positive" and label == "pos_gate") or (polarity == "negative" and label == "neg_gate"):
            excluded |= gkeys
            extra_sources[label] = {"path": str(Path(gdir) / "molecules.parquet"), "keys": len(gkeys)}

    # Align holdout formulas with locked Gate holdouts (so v2 is directly comparable on the exact locked Gate!)
    v1_tdir = pos_v1 if polarity == "positive" else neg_v1
    if v1_tdir is not None:
        v1_tdir = Path(v1_tdir)
        hm_p = v1_tdir / "holdout_molecules.parquet"
        if hm_p.exists():
            hm = pd.read_parquet(hm_p, columns=["molecule_key", "inchikey14", "glacier_formula"])
            hkeys: set[str] = set()
            for col in ("molecule_key", "inchikey14"):
                for v in hm[col].dropna():
                    s = str(v).strip()
                    if s:
                        hkeys.add(s[:14])
            excluded |= hkeys
            holdout_formulas.update(hm["glacier_formula"].dropna().astype(str).tolist())
            extra_sources[f"{polarity}_v1_holdouts"] = {
                "path": str(hm_p),
                "keys": len(hkeys),
                "formulas": int(hm["glacier_formula"].nunique()),
            }
        ex_p = v1_tdir / "exclusions.json"
        if ex_p.exists():
            ex_doc = json.loads(ex_p.read_text())
            for k in ("group_a_formulas", "group_a_cho_formulas", "neg_group_a_formulas", "neg_group_a_cho_formulas"):
                if isinstance(ex_doc.get(k), list):
                    holdout_formulas.update(str(f) for f in ex_doc[k])

    meta = {
        "polarity": polarity,
        "total_excluded_blocks": len(excluded),
        "holdout_formulas": len(holdout_formulas),
        "base_exclusions": base_meta,
        "extra_sources": extra_sources,
    }
    return excluded, holdout_formulas, meta


def _rdkit_ik14_set(smiles_iter) -> set[str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    for s in smiles_iter:
        if not isinstance(s, str) or not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None:
            ik = Chem.MolToInchiKey(m)
            if ik:
                out.add(ik[:14])
    return out


def audit_glacier_v2_leakage(
    table_dir: Path,
    rivals_dir: Path | None,
    polarity: str,
    pos_gate_dir: Path | None = None,
    neg_gate_dir: Path | None = None,
    recompute_rdkit_ik14: bool = True,
) -> dict[str, int]:
    """Comprehensive zero-leakage audit over table (+ optional rivals), checking keys, InChIKey14, and RDKit InChIKey14.

    Raises RuntimeError if ANY overlap count is nonzero.
    """
    excluded, holdout_formulas, _ = collect_all_v2_exclusions(
        polarity, pos_gate_dir=pos_gate_dir, neg_gate_dir=neg_gate_dir
    )
    table_dir = Path(table_dir)
    df = pd.read_parquet(
        table_dir / "spectra.parquet",
        columns=["split", "molecule_key", "inchikey14", "glacier_smiles", "glacier_formula", "fold"],
    )
    if (table_dir / "exclusions.json").exists():
        ex_doc = json.loads((table_dir / "exclusions.json").read_text())
        for k in ("group_a_formulas", "group_a_cho_formulas", "neg_group_a_formulas", "neg_group_a_cho_formulas"):
            if isinstance(ex_doc.get(k), list):
                holdout_formulas.update(str(f) for f in ex_doc[k])

    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]

    pos_blocks = set(df["molecule_key"].astype(str).str.slice(0, 14)) | set(df["inchikey14"].astype(str).str.slice(0, 14))
    tr_blocks = set(tr["molecule_key"].astype(str).str.slice(0, 14)) | set(tr["inchikey14"].astype(str).str.slice(0, 14))
    va_blocks = set(va["molecule_key"].astype(str).str.slice(0, 14)) | set(va["inchikey14"].astype(str).str.slice(0, 14))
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

    # Check 5-fold formula disjointness
    fold_forms = [set(tr.loc[tr["fold"] == f, "glacier_formula"].dropna().astype(str)) for f in range(5)]
    fold_ov = 0
    for i in range(5):
        for j in range(i + 1, 5):
            fold_ov += len(fold_forms[i] & fold_forms[j])
    audit["train_fold_formula_overlap"] = int(fold_ov)

    if recompute_rdkit_ik14:
        uniq_pos_smi = df["glacier_smiles"].dropna().astype(str).unique().tolist()
        if len(uniq_pos_smi) <= 30000:
            pos_rdkit_ik = _rdkit_ik14_set(uniq_pos_smi)
        else:
            from multiprocessing import get_context

            n_p = min(24, max(1, (len(uniq_pos_smi) + 14999) // 15000))
            chunks = [uniq_pos_smi[i : i + 15000] for i in range(0, len(uniq_pos_smi), 15000)]
            pos_rdkit_ik = set()
            with get_context("spawn").Pool(n_p) as pool_mp:
                for part in pool_mp.imap_unordered(_rdkit_ik14_set, chunks):
                    pos_rdkit_ik |= part
        audit["positives_rdkit_ik14_vs_excluded_overlap"] = len(pos_rdkit_ik & excluded)

    if rivals_dir is not None:
        rivals_dir = Path(rivals_dir)
        pool = pd.read_parquet(rivals_dir / "rival_pool.parquet", columns=["rival_id", "key", "inchikey14", "glacier_smiles"])
        tr_r = pd.read_parquet(rivals_dir / "train_rivals.parquet", columns=["molecule_key", "rival_id"])
        va_r = pd.read_parquet(rivals_dir / "val_rivals.parquet", columns=["molecule_key", "rival_id"])

        id_to_key = dict(zip(pool["rival_id"].to_numpy(), pool["key"].astype(str).str.slice(0, 14)))
        id_to_ik = dict(zip(pool["rival_id"].to_numpy(), pool["inchikey14"].astype(str).str.slice(0, 14)))
        id_to_smi = dict(zip(pool["rival_id"].to_numpy(), pool["glacier_smiles"].astype(str)))

        pool_blocks = set(pool["key"].astype(str).str.slice(0, 14)) | set(pool["inchikey14"].astype(str).str.slice(0, 14))
        audit["rival_pool_vs_excluded_overlap"] = len(pool_blocks & excluded)

        pos_ik_map = dict(zip(df["molecule_key"].astype(str), df["inchikey14"].astype(str).str.slice(0, 14)))
        pos_gs_map = dict(zip(df["molecule_key"].astype(str), df["glacier_smiles"].astype(str)))

        for tag, rdf in (("train", tr_r), ("val", va_r)):
            if len(rdf) == 0:
                audit[f"{tag}_rivals_self_matches"] = 0
                continue
            r_k = rdf["rival_id"].map(id_to_key)
            r_ik = rdf["rival_id"].map(id_to_ik)
            r_sm = rdf["rival_id"].map(id_to_smi)
            m_k = rdf["molecule_key"].astype(str).str.slice(0, 14)
            m_ik = rdf["molecule_key"].astype(str).map(pos_ik_map)
            m_sm = rdf["molecule_key"].astype(str).map(pos_gs_map)
            audit[f"{tag}_rivals_self_matches"] = int(((r_k == m_k) | (r_ik == m_ik) | (r_sm == m_sm)).sum())

        if recompute_rdkit_ik14:
            pool_smis = pool["glacier_smiles"].dropna().astype(str).unique().tolist()
            if len(pool_smis) <= 30000:
                riv_rdkit_ik = _rdkit_ik14_set(pool_smis)
            else:
                from multiprocessing import get_context

                n_p = min(24, max(1, (len(pool_smis) + 14999) // 15000))
                chunks = [pool_smis[i : i + 15000] for i in range(0, len(pool_smis), 15000)]
                riv_rdkit_ik = set()
                with get_context("spawn").Pool(n_p) as pool_mp:
                    for part in pool_mp.imap_unordered(_rdkit_ik14_set, chunks):
                        riv_rdkit_ik |= part
            audit["rival_pool_rdkit_ik14_vs_excluded_overlap"] = len(riv_rdkit_ik & excluded)

    bad = {k: v for k, v in audit.items() if v != 0}
    if bad:
        raise RuntimeError(f"GLACIER v2 ZERO-LEAKAGE AUDIT FAILED ({polarity}): {bad}")
    return audit
