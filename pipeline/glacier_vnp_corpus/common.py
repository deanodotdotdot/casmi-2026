"""Shared paths, constants, schema and fingerprint utilities for the Track Y2 GLACIER derivative corpus.

Hard rules kept here and in leakage.py:
  - No external-check dataset (CASMI 2022 transfer, CASMI 2017) and no sealed_1_3 row is ever read.
  - Inputs are read from the main checkout's build/ (paths.INPUTS), read-only; writes go to this checkout's
    build/w16b_y2_glacier_vnp_corpus/ (paths.OUT) only.
  - Peer artifacts (the Neural Editor pair pack) are read read-only, by path, never written.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")  # host-sharing cap: <= 4 CPU workers

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from pipeline.paths import INPUTS, OUT

SCHEMA_VERSION = "glacier_vnp_corpus/v1"
WORK = OUT / "w16b_y2_glacier_vnp_corpus"
RESULTS = _ROOT / "pipeline" / "results" / "w16b_y2_glacier_vnp_corpus"

POOL_PQ = INPUTS / "pool" / "pool.parquet"
MMP_LIB_JSON = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
W12_STORE_PQ = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
W13_PACK_MOLS_PQ = INPUTS / "w13_unified_timstof_pack" / "molecules.parquet"
REFERENCE_DIR = INPUTS / "isomer_rank" / "reference"
POS_CKPT = INPUTS / "glacier" / "s3_arm3_v2.pt"
NEG_CKPT = INPUTS / "glacier" / "s3_neg_v2.pt"
POS_CKPT_SHA256 = "64efd4b9ecbf91ce9788a7eda15990ff6895a2f3c265811ffe53e1afccb7456a"
NEG_CKPT_SHA256 = "4cad8b0dcf53cce3619d5237f6a599182a83906241314d9dc3b8303feb2822e9"

# Read-only peer artifacts (Wave 16 Big1A Neural Editor pair pack): the 11,225 evaluation fingerprints and the pack's
# own validation split, so a model trained on this corpus plus that pack keeps the pack's validation clean.
PEER_PAIR_PACK = Path(os.environ.get(
    "GLACIER_VNP_PEER_PAIR_PACK",
    "/home/dean/mass-spec-4-045659-w16-big1-neural-editor/build/w16_big1_neural_editor/pair_pack",
))
PEER_BOARD_MANIFEST = Path(os.environ.get(
    "GLACIER_VNP_PEER_BOARD_MANIFEST",
    "/home/dean/mass-spec-4-045659-w16-big1-neural-editor/build/eval_boardsim_ac/timstof_np_expanded.parquet",
))
PEER_EVAL_FP_SHA256 = "532e7630db1a76e787b483bd2191559a70ffcdc9090c00163bce575d85c58877"
PEER_EVAL_FP_ROWS = 11_225

TAU_CLUSTER = 0.72
FP_BITS = 2048
FP_BYTES = FP_BITS // 8
MIN_MASS = 150.0
MAX_MASS = 1200.0
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")

# Collision energies of the corpus and the stepped merge (the Enveda merge weights, pipeline.isomer_rank.simulated)
ENERGIES_EV = (20.0, 40.0, 60.0)
TOP_K_ENERGY = 64
TOP_K_STEPPED = 100
POLARITIES = {"pos": "[M+H]+", "neg": "[M-H]-"}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def ik14(key: Any) -> str:
    return str(key or "").strip()[:14]


# ------------------------------------------------------------------------------------------- Morgan-2048 fingerprints


def _fp_chunk(smiles: list[str]) -> np.ndarray:
    """Packed Morgan-2048 radius-2 bits (no chirality), big-endian bit order: the bits of
    `boardsim_ac_data.morgan2048_fp` and of the Neural Editor pair pack's `fp2048.npy` / `eval_fp2048.npy`."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS, includeChirality=False)
    out = np.zeros((len(smiles), FP_BYTES), dtype=np.uint8)
    for i, s in enumerate(smiles):
        if not s:
            continue
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="big")
    return out


def morgan2048_packed(smiles: Sequence[str], n_workers: int = 4) -> np.ndarray:
    smiles = [str(s) if s is not None else "" for s in smiles]
    n = len(smiles)
    if n == 0:
        return np.zeros((0, FP_BYTES), np.uint8)
    if n_workers <= 1 or n < 4000:
        return _fp_chunk(smiles)
    step = max(2000, (n + n_workers * 16 - 1) // (n_workers * 16))
    chunks = [smiles[i : i + step] for i in range(0, n, step)]
    from pipeline.threading_guard import mp_worker_initializer

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn"), initializer=mp_worker_initializer) as ex:
        parts = list(ex.map(_fp_chunk, chunks))
    return np.vstack(parts)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount_rows(packed: np.ndarray) -> np.ndarray:
    return _POP8[np.ascontiguousarray(packed, dtype=np.uint8)].sum(axis=1, dtype=np.int32)


try:
    from numba import njit, prange

    @njit(parallel=True, cache=False)
    def _max_tanimoto_kernel(q64, qcnt, e64, ecnt_sorted, tau_stop, lo_frac, out_val, out_arg):  # pragma: no cover
        """Max Tanimoto of each query row against eval rows sorted by popcount. With lo_frac = tau only eval rows
        whose popcount ratio can reach tau are visited (exact for the question "is the maximum >= tau"); with
        lo_frac = 0 every eval row is visited and the maximum is exact. Stops a row once tau_stop is reached."""
        nq = q64.shape[0]
        nw = q64.shape[1]
        ne = ecnt_sorted.shape[0]
        for i in prange(nq):
            ci = qcnt[i]
            best = np.float32(0.0)
            arg = -1
            if ci > 0:
                lo = 0
                hi = ne
                if lo_frac > 0.0:
                    lo = np.searchsorted(ecnt_sorted, np.int64(np.floor(ci * lo_frac)))
                    hi = np.searchsorted(ecnt_sorted, np.int64(np.ceil(ci / lo_frac)) + 1)
                for j in range(lo, hi):
                    inter = 0
                    for w in range(nw):
                        x = q64[i, w] & e64[j, w]
                        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
                        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
                        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
                        inter += np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))
                    u = ci + ecnt_sorted[j] - inter
                    t = np.float32(inter / u) if u > 0 else np.float32(0.0)
                    if t > best:
                        best = t
                        arg = j
                        if best >= tau_stop:
                            break
            out_val[i] = best
            out_arg[i] = arg

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


def max_tanimoto(cand_fp: np.ndarray, eval_fp: np.ndarray, *, tau_stop: float = 1.01, lo_frac: float = 0.0,
                 block: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """(max Tanimoto, argmax eval row in the caller's order) of each candidate row against `eval_fp`.

    Defaults give the exact maximum over every eval row. `tau_stop = lo_frac = tau` answers "is it >= tau" exactly
    and faster (rows below tau get their exact maximum over the popcount-feasible window, which is < tau)."""
    cand_fp = np.ascontiguousarray(cand_fp, dtype=np.uint8)
    eval_fp = np.ascontiguousarray(eval_fp, dtype=np.uint8)
    nq = len(cand_fp)
    vals = np.zeros(nq, np.float32)
    args = np.full(nq, -1, np.int64)
    if nq == 0 or len(eval_fp) == 0:
        return vals, args
    ec = popcount_rows(eval_fp).astype(np.int64)
    order = np.argsort(ec, kind="stable")
    e = np.ascontiguousarray(eval_fp[order])
    ecs = ec[order]
    qc = popcount_rows(cand_fp).astype(np.int64)
    if not _HAS_NUMBA:  # pragma: no cover - numpy fallback (slow, exact)
        bits_e = np.unpackbits(e, axis=1).astype(np.float32)
        for s in range(0, nq, 4096):
            bq = np.unpackbits(cand_fp[s : s + 4096], axis=1).astype(np.float32)
            inter = bq @ bits_e.T
            union = qc[s : s + 4096, None] + ecs[None, :] - inter
            t = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
            vals[s : s + 4096] = t.max(axis=1)
            args[s : s + 4096] = t.argmax(axis=1)
    else:
        for s in range(0, nq, block):
            v = np.zeros(min(block, nq - s), np.float32)
            a = np.full(min(block, nq - s), -1, np.int64)
            _max_tanimoto_kernel(cand_fp[s : s + block].view(np.uint64), qc[s : s + block], e.view(np.uint64), ecs,
                                 float(tau_stop), float(lo_frac), v, a)
            vals[s : s + block] = v
            args[s : s + block] = a
    mapped = np.where(args >= 0, order[np.clip(args, 0, len(order) - 1)], -1)
    return vals, mapped


def congener_mask(cand_fp: np.ndarray, eval_fp: np.ndarray, tau: float = TAU_CLUSTER) -> np.ndarray:
    """True where a candidate has Morgan-2048 Tanimoto >= tau to any eval row (exact)."""
    v, _ = max_tanimoto(cand_fp, eval_fp, tau_stop=tau, lo_frac=tau)
    return v >= tau
