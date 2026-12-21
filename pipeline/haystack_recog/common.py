"""Shared paths, canonicalization, chemistry helpers, and bootstrap utilities for `w16-haystack-recog`."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import numpy as np

from pipeline.paths import INPUTS, OUT, ROOT

WORK = OUT / "w16_haystack_recog"
RESULTS = ROOT / "pipeline" / "results" / "w16_haystack_recog"

# Read-only peer inputs (never modified).
BIG1D_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1d-denovo-gen/build/w16_big1d_denovo_gen")
BIG1C_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
Z1_GEN_CHUNKS = Path("/home/dean/mass-spec-6-0a5a15-w16b-z1-divdec/build/w16b_z1_divdec/colab/remote/gen/chunks")
Z5_BUILD = Path("/home/dean/mass-spec-6-0a5a15-w16b-z5-brics-recomb/build/w16b_z5_brics_recomb")
Z7_BUILD = Path("/home/dean/mass-spec-6-0a5a15-w16b-z7-verifier-union/build/w16b_z7_verifier_union")
Z8_MISS_TABLE = Path(
    "/home/dean/mass-spec-6-0a5a15-w16b-z8-recall-autopsy/pipeline/results/w16b_z8_recall_autopsy/miss_table.parquet"
)

EVAL_TRUTH = BIG1D_BUILD / "eval_truth.parquet"
EVAL_PACK_QUERIES = BIG1D_BUILD / "eval_pack" / "queries.parquet"
PLACER_CANDS = BIG1C_BUILD / "cands_p3_twohop_y4.parquet"
PLACER_QUERIES = BIG1C_BUILD / "queries_p3_reach_y4.parquet"
BIG1D_V1_CANDS = BIG1D_BUILD / "colab" / "candidates.parquet"
BIG1D_V2_CANDS = BIG1D_BUILD / "v2" / "colab" / "candidates.parquet"
BIG1D_V3_CE_CANDS = BIG1D_BUILD / "v3" / "colab" / "gen_best_val_ce" / "candidates.parquet"
BIG1D_V3_LIFT_CANDS = BIG1D_BUILD / "v3" / "colab" / "gen_best_val_lift" / "candidates.parquet"
Z5_CANDS = Z5_BUILD / "cands_K40_brics_extra_3p.parquet"
Z5_ANALOGUES = Z5_BUILD / "analogues_K40_brics_extra_3p.parquet"

FP2048_TAUT_PATH = Z7_BUILD / "fp2048_taut.npy"
REF_STRUCTS_TAUT_FP_PATH = Z7_BUILD / "ref_structs_taut_fp.npy"
REF_STRUCTS_PATH = INPUTS / "orth_anacross" / "ref_structs_v1.parquet"
REF_META_PATH = INPUTS / "orth_anacross" / "ref_meta.npz"
INDEX_ARROW_PATH = INPUTS / "formula_to_isomer" / "index" / "index.arrow"
DEV04_MOLECULES_PATH = INPUTS / "dev04_cube" / "molecules.parquet"
DEV04_BASE_CANDS_PATH = INPUTS / "dev04_cube" / "base_candidates.parquet"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

CONDITION = "B_tier3b"
TAU = 0.72
DEFAULT_SEED = 20261209
MAX_CPU_WORKERS = 6
N_BOOT = 2000
BOOT_SEED = 0
STEREO_TOKENS = ("@", "/", "\\")
K_GRID = (25, 50, 100, 200, 500, 1000)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_cpu_limits(n_threads: int = MAX_CPU_WORKERS) -> int:
    """Cap thread counts for shared-host compliance (<= 6 cores)."""
    n = max(1, min(int(n_threads), MAX_CPU_WORKERS))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(n)
    return n


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=_json_default) + "\n")
    tmp.replace(p)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def canonical_nostereo_smiles(smiles: str) -> str | None:
    """Identical canonicalization applied to BOTH truth and every decoy:
    remove stereochemistry and emit canonical non-isomeric SMILES."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        out = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:
        return None
    if not out or any(tok in out for tok in STEREO_TOKENS):
        return None
    # Round-trip sanitize check
    mol2 = Chem.MolFromSmiles(out)
    if mol2 is None:
        return None
    return out


def mol_formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def formula_key_of(formula: str) -> int:
    """Encode a Hill-system formula string to the repo's int64 formula_key."""
    from pipeline.formula import rules

    c = rules.parse_formula(str(formula))
    if c is None:
        raise ValueError(f"Unparseable formula: {formula!r}")
    return int(rules.pack_keys(c)[0])


def batch_competition_keys(smiles: Sequence[str | None], n_threads: int = MAX_CPU_WORKERS) -> list[str | None]:
    """Compute exact competition_key via fast_chem native if available, else RDKit fallback."""
    import pipeline.fast_chem as fc

    if fc.native_available():
        return fc.batch_competition_keys(smiles, n_threads=min(int(n_threads), MAX_CPU_WORKERS))
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out: list[str | None] = []
    for s in smiles:
        if not s:
            out.append(None)
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(None)
            continue
        try:
            cm = te.Canonicalize(m)
            ik = Chem.MolToInchiKey(cm)
            out.append(ik[:14] if ik and len(ik) >= 14 else None)
        except Exception:
            out.append(None)
    return out


def load_protected_keys() -> set[str]:
    """Load protected held-out keys strictly via `pipeline.evaluation.identity.load_protected()`."""
    from pipeline.evaluation import identity

    prot = identity.load_protected(FROZEN_DIR)
    return {str(k) for k in prot.get("keys", []) if k}


def load_index_db_keys(formula_keys: Iterable[int] | None = None) -> set[str]:
    """Load in-DB competition keys from `index.arrow`, optionally filtered to a set of formula_keys."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    fk_arr = pa.array(sorted({int(x) for x in formula_keys}), type=pa.int64()) if formula_keys is not None else None
    keys: set[str] = set()
    with open(INDEX_ARROW_PATH, "rb") as fh:
        reader = ipc.open_file(fh)
        for i in range(reader.num_record_batches):
            b = reader.get_batch(i)
            if fk_arr is not None:
                mask = pc.is_in(b.column("formula_key"), value_set=fk_arr)
                if not pc.any(mask).as_py():
                    continue
                k_col = pc.filter(b.column("key"), mask).to_pylist()
            else:
                k_col = b.column("key").to_pylist()
            keys.update(str(k) for k in k_col if k)
    return keys


def tautomer_forms(smiles: Sequence[str]) -> list[str]:
    """Each SMILES plus its RDKit canonical tautomer (for 4-way tautomer-safe Class 3B exclusion)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out: list[str] = []
    for s in smiles:
        if not s:
            continue
        out.append(s)
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            t = Chem.MolToSmiles(te.Canonicalize(m))
        except Exception:
            continue
        if t and t not in out:
            out.append(t)
    return out


def packed_morgan2048(smiles: str) -> np.ndarray | None:
    """Morgan r=2 2048-bit fingerprint packed into 256 uint8 bytes (matching `ref_structs_taut_fp.npy`)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    arr = gen.GetFingerprintAsNumPy(m)
    return np.packbits(arr.astype(np.uint8))


def tanimoto_packed(fps: np.ndarray, qfp: np.ndarray) -> np.ndarray:
    """Vectorized Tanimoto between packed uint8 [N, 256] array and [256] query vector."""
    inter = np.bitwise_count(fps & qfp[None, :]).sum(axis=1, dtype=np.int64)
    pop_a = np.bitwise_count(fps).sum(axis=1, dtype=np.int64)
    pop_q = int(np.bitwise_count(qfp).sum())
    union = pop_a + pop_q - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def cluster_bootstrap_ci(
    values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> tuple[float, float]:
    """95% cluster-bootstrap CI of the mean."""
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    uc, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=vals, minlength=len(uc))
    cnts = np.bincount(inv, minlength=len(uc))
    est = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        s = rng.integers(0, len(uc), size=len(uc))
        est[i] = sums[s].sum() / max(1, cnts[s].sum())
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))
