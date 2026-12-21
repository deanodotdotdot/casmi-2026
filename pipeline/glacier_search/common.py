"""Shared paths, CPU caps, canonicalization, and chemistry helpers for `w16-w1a-glacier-search`."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import numpy as np

from pipeline.paths import INPUTS, OUT, ROOT

WORK = OUT / "w16_w1a_glacier_search"
RESULTS = ROOT / "pipeline" / "results" / "w16_w1a_glacier_search"

# Read-only peer inputs (NEVER modified).
HAYSTACK_BUILD = Path("/home/dean/mass-spec-w16-haystack-recog/build/w16_haystack_recog")
HAYSTACK_SCORED = HAYSTACK_BUILD / "haystack_scored.parquet"
HAYSTACK_QUERIES = HAYSTACK_BUILD / "queries_100.parquet"

Z8_MISS_TABLE = Path(
    "/home/dean/mass-spec-6-0a5a15-w16b-z8-recall-autopsy/pipeline/results/w16b_z8_recall_autopsy/miss_table.parquet"
)
BIG1D_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1d-denovo-gen/build/w16_big1d_denovo_gen")
BIG1C_BUILD = Path("/home/dean/mass-spec-4-045659-w16-big1c-c3-placer/build/w16_big1c_c3_placer")
Z7_BUILD = Path("/home/dean/mass-spec-6-0a5a15-w16b-z7-verifier-union/build/w16b_z7_verifier_union")
Z9_BUILD = Path("/home/dean/mass-spec-6-0a5a15-w16b-z9-brics-uncapped/build/w16b_z9_brics_uncapped")

EVAL_TRUTH = BIG1D_BUILD / "eval_truth.parquet"
EVAL_PACK_QUERIES = BIG1D_BUILD / "eval_pack" / "queries.parquet"
EVAL_PACK_SHIPPED_TOP3 = BIG1D_BUILD / "eval_pack_shipped_top3" / "rows.parquet"
V3_DIVDEC_SHIPPED_CHUNKS = BIG1D_BUILD / "v3_divdec" / "scored" / "shipped_top3" / "gen" / "chunks"
V3_DIVDEC_LEGACY_CHUNKS = BIG1D_BUILD / "v3_divdec" / "scored" / "legacy" / "gen" / "chunks"

PLACER_CANDS = BIG1C_BUILD / "cands_p3_twohop_y4.parquet"
PLACER_QUERIES = BIG1C_BUILD / "queries_p3_reach_y4.parquet"

Z9_PREP = Z9_BUILD / "prep.json.gz"
Z9_TOP100 = Z9_BUILD / "top100.parquet"
Z7_FP2048_TAUT = Z7_BUILD / "fp2048_taut.npy"
Z7_REF_STRUCTS_TAUT_FP = Z7_BUILD / "ref_structs_taut_fp.npy"

INDEX_ARROW_PATH = INPUTS / "formula_to_isomer" / "index" / "index.arrow"
DEV04_MOLECULES_PATH = INPUTS / "dev04_cube" / "molecules.parquet"
DEV04_BASE_CANDS_PATH = INPUTS / "dev04_cube" / "base_candidates.parquet"
FROZEN_DIR = ROOT / "legacy-pipeline" / "benchmark" / "frozen"

CONDITION = "B_tier3b"
TAU = 0.72
DEFAULT_SEED = 20261209
MAX_CPU_WORKERS = 8
STEREO_TOKENS = ("@", "/", "\\")

ENS4_CKPTS: tuple[tuple[str, str], ...] = (
    ("cos_A_ema", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt"),
    ("cos_B_ema", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt"),
    ("cos_sim67", "isomer_rank/ranker/sim67.pt"),
    ("cos_final30B", "isomer_rank/ranker/final30B.pt"),
)
W13C1_CKPT_REL = "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
GLACIER_POS_REL = "glacier/s3_arm3_v2.pt"
GLACIER_NEG_REL = "glacier/s3_neg_v2.pt"

FORBIDDEN_LABEL_COLS = frozenset(
    {
        "is_truth",
        "is_answer",
        "answer",
        "truth",
        "answer_ckey",
        "truth_smiles",
        "truth_smiles_canon",
        "truth_key",
        "truth_formula",
        "miss_label",
        "primary_wall",
        "tanimoto_to_truth",
        "is_adversarial_regio",
    }
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_cpu_limits(n_threads: int = MAX_CPU_WORKERS) -> int:
    """Cap thread counts for shared-host compliance (<= 8 cores)."""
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


def dump_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=_json_default) + "\n")
    tmp.replace(p)


def canonical_nostereo_smiles(smiles: str) -> str | None:
    """Remove stereochemistry, enforce single component, and emit canonical non-isomeric SMILES."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        out = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    if not out or "." in out or any(tok in out for tok in STEREO_TOKENS):
        return None
    mol2 = Chem.MolFromSmiles(out)
    if mol2 is None or len(Chem.GetMolFrags(mol2)) != 1:
        return None
    return Chem.MolToSmiles(mol2, isomericSmiles=False, canonical=True)


def mol_formula(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def formula_key_of(formula: str) -> int:
    from pipeline.formula import rules

    c = rules.parse_formula(str(formula))
    if c is None:
        raise ValueError(f"Unparseable formula: {formula!r}")
    return int(rules.pack_keys(c)[0])


def batch_competition_keys(smiles: Sequence[str | None], n_threads: int = MAX_CPU_WORKERS) -> list[str | None]:
    """Compute exact competition_key via fast_chem native if available, else RDKit fallback."""
    import pipeline.fast_chem as fc

    if fc.is_available():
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
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def load_protected_keys() -> set[str]:
    """Load protected held-out keys strictly via `pipeline.evaluation.identity.load_protected()`."""
    from pipeline.evaluation import identity

    prot = identity.load_protected(FROZEN_DIR)
    return {str(k) for k in prot.get("keys", []) if k}


def load_index_db_keys(formula_keys: Iterable[int] | None = None) -> set[str]:
    """Load in-DB competition keys from `index.arrow`, optionally filtered to a set of uint64 formula_keys."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    fk_arr = pa.array(sorted({int(x) for x in formula_keys}), type=pa.uint64()) if formula_keys is not None else None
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


def load_index_db_rows(formula_keys: Iterable[int]) -> list[tuple[int, str, str]]:
    """Load `(formula_key, key, smiles)` tuples from `index.arrow` for a set of uint64 formula_keys."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.ipc as ipc

    fks = sorted({int(x) for x in formula_keys})
    if not fks:
        return []
    fk_arr = pa.array(fks, type=pa.uint64())
    rows: list[tuple[int, str, str]] = []
    with open(INDEX_ARROW_PATH, "rb") as fh:
        reader = ipc.open_file(fh)
        for i in range(reader.num_record_batches):
            b = reader.get_batch(i)
            mask = pc.is_in(b.column("formula_key"), value_set=fk_arr)
            if not pc.any(mask).as_py():
                continue
            fk_col = pc.filter(b.column("formula_key"), mask).to_pylist()
            k_col = pc.filter(b.column("key"), mask).to_pylist()
            s_col = pc.filter(b.column("smiles"), mask).to_pylist()
            for fk, k, s in zip(fk_col, k_col, s_col):
                if k:
                    rows.append((int(fk), str(k), str(s or "")))
    return rows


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
        except Exception:  # noqa: BLE001
            continue
        if t and t not in out:
            out.append(t)
    return out


def packed_morgan2048(smiles: str) -> np.ndarray | None:
    """Morgan r=2 2048-bit fingerprint packed into 256 uint8 bytes."""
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


def zscore_1d(vals: np.ndarray) -> np.ndarray:
    """Finite-safe per-query z-score (non-finite -> 0.0)."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return out
    v = arr[fin]
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[fin] = (v - mu) / sd
    return out


def derangement(n: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Deterministic derangement of 0..n-1 (perm[i] != i for all i when n >= 2)."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p.astype(np.int64)
    return np.roll(np.arange(n, dtype=np.int64), 1)
