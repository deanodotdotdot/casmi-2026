"""Paths, constants and the pure helpers of the naturally-absent class-3 cohort (benchmark/class3_absent/).

The helpers here read no input file, so tests/test_class3_absent.py covers them on synthetic data: the chemistry classes,
the generic Murcko scaffold, the scaffold-blocked split, the query-spectrum choice, the packed fingerprints and their
maximum Tanimoto, and the scaffold-clustered bootstrap.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", "/home/dean/mass-spec"))
LIBRARY = INPUT / "build" / "clean" / "combined.parquet"
POOL = INPUT / "build" / "pool" / "pool.parquet"
MULTIPLEX_DIR = INPUT / "data" / "gnps_multiplex"
BENCH_BUILD = INPUT / "build" / "benchmark"
BUILD = ROOT / "build" / "class3_absent"
RESULTS = ROOT / "results" / "evaluation" / "class3-absent"
EXP1, EXP2 = RESULTS / "exp1", RESULTS / "exp2"

MASS_LO, MASS_HI = 157.0, 1159.0  # the hidden test's range (other_data.md section 3)
TEST_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-")
STRUCTURE_FLAGS = ("charged_structure", "salt_desalted")  # label_flags that speak about the structure, not the spectrum
MAX_QUERIES = 16
SPLIT_SEED = "c3-absent-split-v1"
DEV_SHARE = 0.7
BINS = (0.0, 0.3, 0.5, 0.7, 0.85, 1.0000001)
BIN_LABELS = ("[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 0.85)", "[0.85, 1.0]")
FP_RADIUS, FP_BITS = 2, 2048

# Simple chemistry classes (non-exclusive flags), then one primary class by PRIMARY_ORDER.
SMARTS = {
    "steroid core": "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2",
    "N-acyl amino acid": "[CX3](=O)[NX3;H1][CX4][CX3](=O)[OX2H1,OX1-]",
    "taurine conjugate": "[CX3](=O)[NX3;H1][CH2][CH2]S(=O)(=O)[OX2H1,OX1-]",
    "acyclic secondary amide": "[CX3;!R](=O)[NX3;H1;!R]",
    "fatty chain (8 acyclic C)": "[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]~[C;!R]",
    "glycoside": "[OX2;R1]1[CX4;R1]([OX2,NX3,#6])[CX4;R1][CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1",
    "furanoside": "[OX2;R1]1[CX4;R1]([OX2,NX3,#6])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1",
    "peptide (2 peptide bonds)": "[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)[NX3,OX2,OX1-]",
    "basic ring nitrogen": "[NX3;R;!$(N-[C,S]=[O,S,N]);!$(N-a)]",
    "aromatic ring nitrogen": "[n;R]",
}
PRIMARY_ORDER = ("bile acid or steroid", "peptide", "N-acyl amino acid or amide conjugate", "glycoside", "alkaloid N-heterocycle",
                 "lipid or fatty acyl", "other")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, doc, overwrite: bool = False) -> None:
    """Write a JSON record; completed evidence is never overwritten unless `overwrite` (build/ scratch only)."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"completed evidence already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    raise TypeError(type(x))


def log(msg: str) -> None:
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------------ chemistry

_PATTERNS = None


def patterns() -> dict:
    global _PATTERNS
    if _PATTERNS is None:
        from rdkit import Chem
        _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
        bad = [k for k, v in _PATTERNS.items() if v is None]
        if bad:
            raise ValueError(f"SMARTS do not parse: {bad}")
    return _PATTERNS


def chemistry(mol) -> tuple[list[str], str]:
    """(the SMARTS of SMARTS that match `mol`, its primary class): bile acid or steroid (a steroid core), peptide (two
    peptide bonds in a chain), N-acyl amino acid or amide conjugate (an N-acyl amino acid, a taurine conjugate or an
    acyclic secondary amide), glycoside (a pyranose or furanose ring with an anomeric substituent), alkaloid N-heterocycle
    (a basic or aromatic ring nitrogen), lipid or fatty acyl (eight acyclic carbons in a chain), other; first match wins."""
    hit = [k for k, p in patterns().items() if mol.HasSubstructMatch(p)]
    h = set(hit)
    if "steroid core" in h:
        primary = "bile acid or steroid"
    elif "peptide (2 peptide bonds)" in h:
        primary = "peptide"
    elif h & {"N-acyl amino acid", "taurine conjugate", "acyclic secondary amide"}:
        primary = "N-acyl amino acid or amide conjugate"
    elif h & {"glycoside", "furanoside"}:
        primary = "glycoside"
    elif h & {"basic ring nitrogen", "aromatic ring nitrogen"}:
        primary = "alkaloid N-heterocycle"
    elif "fatty chain (8 acyclic C)" in h:
        primary = "lipid or fatty acyl"
    else:
        primary = "other"
    return hit, primary


def generic_scaffold(mol) -> str:
    """The generic Murcko scaffold's canonical SMILES (every atom carbon, every bond single); "" for an acyclic molecule."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    if mol is None or mol.GetRingInfo().NumRings() == 0:
        return ""
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        gen = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(gen)
    except Exception:  # noqa: BLE001
        return "?" + Chem.MolToSmiles(mol)


def destereo_mol(smiles: str):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
    return mol


_GEN = None


def packed_fp(mol) -> np.ndarray | None:
    """(FP_BITS // 8,) uint8: the packed Morgan fingerprint (radius 2, 2,048 bits) of a molecule, None for None."""
    global _GEN
    if mol is None:
        return None
    if _GEN is None:
        from rdkit.Chem import rdFingerprintGenerator
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return np.packbits(_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))


def as_words(packed: np.ndarray) -> np.ndarray:
    """(n, 256) uint8 packed fingerprints as (n, 32) uint64 words (for np.bitwise_count)."""
    packed = np.ascontiguousarray(packed, np.uint8)
    return packed.view(np.uint64).reshape(len(packed), -1)


def max_tanimoto(q: np.ndarray, lib: np.ndarray, lib_pop: np.ndarray, exclude: np.ndarray | None = None) -> tuple[float, int]:
    """(the maximum Tanimoto of one fingerprint `q` (32 uint64 words) to the rows of `lib` ((n, 32) uint64, `lib_pop` their
    bit counts) outside `exclude` (a boolean mask or None), the row of the maximum; (nan, -1) when nothing is compared)."""
    if len(lib) == 0:
        return float("nan"), -1
    inter = np.bitwise_count(lib & q[None, :]).sum(axis=1, dtype=np.int32)
    qpop = int(np.bitwise_count(q).sum())
    union = lib_pop + qpop - inter
    t = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    if exclude is not None:
        t = np.where(exclude, -1.0, t)
    j = int(np.argmax(t))
    return (float(t[j]), j) if t[j] >= 0 else (float("nan"), -1)


_KERNEL = None


def _kernel():
    """The numba kernel of max_tanimoto_many (compiled once per process)."""
    global _KERNEL
    if _KERNEL is None:
        from numba import njit, prange

        @njit(inline="always")
        def popcount64(x):
            x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
            x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
            return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)

        @njit(parallel=True, nogil=True)
        def run(Q, qpop, L, lpop, excluded, best, arg):
            for i in prange(Q.shape[0]):
                b, a = -1.0, -1
                for j in range(L.shape[0]):
                    if excluded[j]:
                        continue
                    inter = 0
                    for k in range(L.shape[1]):
                        inter += popcount64(Q[i, k] & L[j, k])
                    union = qpop[i] + lpop[j] - inter
                    t = inter / union if union > 0 else 0.0
                    if t > b:
                        b, a = t, j
                best[i], arg[i] = b, a
        _KERNEL = run
    return _KERNEL


def max_tanimoto_many(Q: np.ndarray, L: np.ndarray, lpop: np.ndarray, excluded: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """max_tanimoto for every row of `Q` ((m, 32) uint64) at once, in parallel (numba): (best Tanimoto, its row of `L`;
    NaN and -1 when every row is excluded). Ties keep the first row, as numpy's argmax does."""
    Q = np.ascontiguousarray(Q, np.uint64)
    L = np.ascontiguousarray(L, np.uint64)
    qpop = np.bitwise_count(Q).sum(axis=1).astype(np.int64)
    excl = np.zeros(len(L), np.bool_) if excluded is None else np.ascontiguousarray(excluded, np.bool_)
    best, arg = np.empty(len(Q)), np.empty(len(Q), np.int64)
    if len(Q):
        _kernel()(Q, qpop, L, np.asarray(lpop, np.int64), excl, best, arg)
    best[arg < 0] = np.nan
    return best, arg


def bin_counts(values) -> dict:
    """{bin label: count} over BINS, plus the median and the number of values (NaN left out and counted)."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    c, _ = np.histogram(v[ok], bins=BINS)
    return {"n": int(len(v)), "missing": int((~ok).sum()), "median": round(float(np.median(v[ok])), 4) if ok.any() else None,
            "bins": {lab: int(x) for lab, x in zip(BIN_LABELS, c)}, "shares": {lab: round(float(x) / max(int(ok.sum()), 1), 4) for lab, x in zip(BIN_LABELS, c)}}


# --------------------------------------------------------------------------------------------------- split and queries

def block_of(molecule_key: str, scaffold: str) -> str:
    """The split's block: the generic scaffold, or the molecule itself when it is acyclic (or the scaffold failed)."""
    return scaffold if scaffold and not scaffold.startswith("?") else f"acyclic:{molecule_key}"


def scaffold_split(keys, scaffolds, share: float = DEV_SHARE, seed: str = SPLIT_SEED) -> dict:
    """{molecule key: "dev" or "confirmation"}: the blocks (block_of) in the order of sha256(seed, block), dealt to dev
    until it holds `share` of the molecules (a block is never split); the rest to confirmation."""
    keys, scaffolds = list(keys), list(scaffolds)
    blocks: dict[str, list[str]] = {}
    for k, s in zip(keys, scaffolds):
        blocks.setdefault(block_of(k, s), []).append(k)
    order = sorted(blocks, key=lambda b: hashlib.sha256(f"{seed}\x00{b}".encode()).hexdigest())
    target, n, out = share * len(keys), 0, {}
    for b in order:
        part = "dev" if n < target else "confirmation"
        for k in blocks[b]:
            out[k] = part
        if part == "dev":
            n += len(blocks[b])
    return out


def choose_queries(rows, max_n: int = MAX_QUERIES) -> list[int]:
    """The query spectra of one molecule from its eligible rows (a DataFrame with `observation_key`, `adduct`,
    `instrument_class`): timsTOF rows first, then the others; within each, round robin over the adducts (adducts in
    TEST_ADDUCTS order, rows within an adduct by observation key); at most `max_n`. Returns the rows' index labels."""
    order = {a: i for i, a in enumerate(TEST_ADDUCTS)}
    out: list[int] = []
    for tims in (True, False):
        part = rows[(rows["instrument_class"] == "timsTOF") == tims]
        by = {}
        for idx, a, ok in sorted(zip(part.index, part["adduct"], part["observation_key"]), key=lambda t: (order.get(t[1], 99), t[2])):
            by.setdefault(a, []).append(idx)
        queues = [by[a] for a in sorted(by, key=lambda a: order.get(a, 99))]
        i = 0
        while any(i < len(q) for q in queues) and len(out) < max_n:
            for q in queues:
                if i < len(q) and len(out) < max_n:
                    out.append(q[i])
            i += 1
        if len(out) >= max_n:
            break
    return out


# ------------------------------------------------------------------------------------------------------- the bootstrap

def cluster_bootstrap(values, clusters, n: int = 1000, seed: int = 0) -> dict:
    """The mean of per-molecule `values` with a 95 % percentile interval from resampling the `clusters` (scaffold blocks)
    with replacement, every molecule of a drawn cluster counted with the cluster's multiplicity."""
    v = np.asarray(values, float)
    cl = np.asarray(clusters, object)
    if len(v) == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "clusters": 0}
    u, inv = np.unique(cl.astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(u))
    cnts = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(n):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        means[i] = (w @ sums) / max(w @ cnts, 1e-12)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "clusters": int(len(u))}
