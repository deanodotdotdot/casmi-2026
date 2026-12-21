"""High-throughput C++20 + OpenMP native batch RDKit featurization engine (`pipeline.fast_chem`).

Provides 100% bit-exact batch implementations of every hot CPU RDKit featurization path
in the production 0.494 stack:
  - `batch_competition_keys(smiles, n_threads=4)`
  - `batch_ens4_fingerprints(smiles, n_threads=4)`
  - `batch_fp5286(smiles, n_threads=4)`
  - `batch_anacross_chem(smiles, n_threads=4)`
  - `batch_compact_graphs(smiles, strip_stereo=False, multi_hop_max_dist=10, spatial_pos_max=1024, fp16_x=True, n_threads=4)`
  - `batch_featurize_all(smiles, ...)` (single-parse shared ROMol pipeline for all 5 outputs)
"""
from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path
import threading
from typing import Any, Sequence

import numpy as np

from pipeline.paths import INPUTS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PKG_DIR = Path(__file__).resolve().parent
_ENV_SO = "MASS_SPEC_FAST_CHEM_SO"
_ENV_DISABLE = "MASS_SPEC_DISABLE_FAST_CHEM"
_CANDIDATE_SO_PATHS = (
    _PKG_DIR / "_fast_chem_native.so",
    _REPO_ROOT / "build" / "fast_chem" / "_fast_chem_native.so",
    INPUTS / "fast_chem" / "_fast_chem_native.so",
)

NODE_FEAT_DIM = 89
EDGE_FEAT_DIM = 30
FP5286_PACKED_BYTES = 661
ANACROSS_FP_BYTES = 256

MUTATOR_MOVE_NAMES: tuple[str, ...] = (
    "relocate",
    "flip_ester",
    "flip_amide",
    "carbonyl_shift",
    "alkene_shift",
    "ring_hetero_swap",
    "cyclize_unsat",
    "ring_open_to_unsat",
    "ring_resize_56",
)
MUTATOR_MOVE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(MUTATOR_MOVE_NAMES)}
ALL_MUTATOR_MOVES_MASK: int = (1 << len(MUTATOR_MOVE_NAMES)) - 1


def moves_to_mask(moves: Sequence[str] | None) -> int:
    """Convert a sequence of unary move names into the C++ `uint32_t` move bitmask."""
    if moves is None:
        return ALL_MUTATOR_MOVES_MASK
    mask = 0
    for name in moves:
        if name not in MUTATOR_MOVE_TO_ID:
            raise ValueError(f"Unknown mutator move {name!r}; expected subset of {MUTATOR_MOVE_NAMES}")
        mask |= 1 << MUTATOR_MOVE_TO_ID[name]
    return mask


class _MutatedBatch(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int32),
        ("smiles_buf", ctypes.POINTER(ctypes.c_char)),
        ("smiles_off", ctypes.POINTER(ctypes.c_int64)),
        ("seed_idx", ctypes.POINTER(ctypes.c_int32)),
        ("move_id", ctypes.POINTER(ctypes.c_uint8)),
    ]


class _MutatedTier1Batch(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int32),
        ("smiles_buf", ctypes.POINTER(ctypes.c_char)),
        ("smiles_off", ctypes.POINTER(ctypes.c_int64)),
        ("seed_idx", ctypes.POINTER(ctypes.c_int32)),
        ("move_id", ctypes.POINTER(ctypes.c_uint8)),
        ("ens4_lens", ctypes.POINTER(ctypes.c_int32)),
        ("ens4_idx", ctypes.POINTER(ctypes.c_uint16)),
        ("ens4_cnt", ctypes.POINTER(ctypes.c_uint16)),
        ("ens4_total_nnz", ctypes.c_int64),
        ("fp5286_packed", ctypes.POINTER(ctypes.c_uint8)),
        ("fp5286_ok", ctypes.POINTER(ctypes.c_uint8)),
        ("comp_keys", ctypes.POINTER(ctypes.c_char)),
        ("h1_scores", ctypes.POINTER(ctypes.c_double)),
    ]


class _FlatGraphBatch(ctypes.Structure):
    _fields_ = [
        ("num_atoms", ctypes.POINTER(ctypes.c_int32)),
        ("num_bonds", ctypes.POINTER(ctypes.c_int32)),
        ("x_off", ctypes.POINTER(ctypes.c_int64)),
        ("sp_off", ctypes.POINTER(ctypes.c_int64)),
        ("bf_off", ctypes.POINTER(ctypes.c_int64)),
        ("pe_off", ctypes.POINTER(ctypes.c_int64)),
        ("x_data", ctypes.POINTER(ctypes.c_float)),
        ("deg_data", ctypes.POINTER(ctypes.c_uint8)),
        ("sp_data", ctypes.POINTER(ctypes.c_int16)),
        ("bf_data", ctypes.POINTER(ctypes.c_float)),
        ("pe_data", ctypes.POINTER(ctypes.c_int16)),
    ]


_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_LOAD_FAILED_PATH: str | None = None
_LOAD_LOCK = threading.Lock()


def reset_load_cache() -> None:
    """Reset cached native library load/failure state (primarily for tests)."""
    global _LIB, _LIB_PATH, _LOAD_FAILED_PATH
    with _LOAD_LOCK:
        _LIB = None
        _LIB_PATH = None
        _LOAD_FAILED_PATH = None


def _preload_rdkit_libs() -> None:
    """Preload RDKit shared libs with RTLD_GLOBAL so `_fast_chem_native.so` resolves
    symbols regardless of where `rdkit==2026.3.3` is installed (including Kaggle offline)."""
    import rdkit  # noqa: F401
    from rdkit import Chem  # noqa: F401

    site_packages = Path(rdkit.__file__).resolve().parent.parent
    rdkit_libs = site_packages / "rdkit.libs"
    if rdkit_libs.is_dir():
        for name in (
            "RDGeneral",
            "DataStructs",
            "GraphMol",
            "SmilesParse",
            "SubstructMatch",
            "ChemTransforms",
            "Descriptors",
            "PartialCharges",
            "Fingerprints",
            "MolStandardize",
            "Inchi",
            "RDInchiLib",
        ):
            for p in sorted(glob.glob(str(rdkit_libs / f"libRDKit{name}-*.so.1"))):
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)


def _is_disabled() -> bool:
    return os.environ.get(_ENV_DISABLE, "").strip().lower() in ("1", "true", "yes", "on")


def _candidate_so_paths() -> tuple[Path, ...]:
    env_p = os.environ.get(_ENV_SO, "").strip()
    raw = ((Path(env_p).expanduser(),) if env_p else ()) + _CANDIDATE_SO_PATHS
    seen: set[str] = set()
    out: list[Path] = []
    for p in raw:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return tuple(out)


def find_native_path() -> Path | None:
    for p in _candidate_so_paths():
        if p.is_file():
            return p
    return None


def default_n_threads(requested: int | None = None, *, max_threads: int = 8) -> int:
    """Resolve OpenMP thread count without oversubscribing CPU.

    Honors explicit `requested > 0`, otherwise `OMP_NUM_THREADS` (capped by `max_threads`),
    otherwise `min(4, os.cpu_count() or 1)`.
    """
    if requested is not None:
        v = int(requested)
        if v > 0:
            return v
    omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if omp:
        try:
            v = int(omp)
            if v > 0:
                return min(v, max_threads) if max_threads > 0 else v
        except ValueError:
            pass
    cpus = os.cpu_count() or 1
    return max(1, min(4, cpus, max_threads if max_threads > 0 else cpus))


def load_native() -> ctypes.CDLL:
    global _LIB, _LIB_PATH, _LOAD_FAILED_PATH
    so_path = find_native_path()
    if _LIB is not None and _LIB_PATH == so_path:
        return _LIB

    with _LOAD_LOCK:
        so_path = find_native_path()
        if _LIB is not None and _LIB_PATH == so_path:
            return _LIB
        if so_path is None:
            raise FileNotFoundError(
                "Native library `_fast_chem_native.so` not found. "
                "Build it with `.venv/bin/python -I pipeline/fast_chem/build_native.py`."
            )
        try:
            _preload_rdkit_libs()
            lib = ctypes.CDLL(str(so_path))
        except Exception:
            _LOAD_FAILED_PATH = str(so_path)
            raise

        # Declare signatures
        c_str_p = ctypes.POINTER(ctypes.c_char_p)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

        lib.fc_free_ptr.argtypes = [ctypes.c_void_p]
        lib.fc_free_ptr.restype = None

        lib.fc_free_graph_batch.argtypes = [ctypes.POINTER(_FlatGraphBatch)]
        lib.fc_free_graph_batch.restype = None

        lib.fc_batch_compkey.argtypes = [ctypes.c_int, c_str_p, ctypes.c_char_p, ctypes.c_int]
        lib.fc_batch_compkey.restype = ctypes.c_int

        lib.fc_batch_ens4.argtypes = [
            ctypes.c_int,
            c_str_p,
            c_i32_p,
            ctypes.POINTER(c_u16_p),
            ctypes.POINTER(c_u16_p),
            c_i64_p,
            ctypes.c_int,
        ]
        lib.fc_batch_ens4.restype = ctypes.c_int

        lib.fc_batch_fp5286.argtypes = [ctypes.c_int, c_str_p, c_u8_p, c_u8_p, ctypes.c_int]
        lib.fc_batch_fp5286.restype = ctypes.c_int

        lib.fc_batch_anacross.argtypes = [
            ctypes.c_int,
            c_str_p,
            c_u8_p,
            c_f64_p,
            c_i16_p,
            c_u8_p,
            c_u8_p,
            c_u8_p,
            c_u8_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.fc_batch_anacross.restype = ctypes.c_int

        lib.fc_batch_graphs.argtypes = [
            ctypes.c_int,
            c_str_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_FlatGraphBatch),
        ]
        lib.fc_batch_graphs.restype = ctypes.c_int

        lib.fc_batch_all.argtypes = [
            ctypes.c_int,
            c_str_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_FlatGraphBatch),
            c_i32_p,
            ctypes.POINTER(c_u16_p),
            ctypes.POINTER(c_u16_p),
            c_i64_p,
            c_u8_p,
            c_u8_p,
            c_u8_p,
            c_f64_p,
            c_i16_p,
            c_u8_p,
            c_u8_p,
            c_u8_p,
            c_u8_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.fc_batch_all.restype = ctypes.c_int

        # Optional Tier-1 C++20/OpenMP mutator + fused featurizer symbols
        if hasattr(lib, "fc_batch_mutate"):
            lib.fc_free_mutated_batch.argtypes = [ctypes.POINTER(_MutatedBatch)]
            lib.fc_free_mutated_batch.restype = None

            lib.fc_batch_mutate.argtypes = [
                ctypes.c_int,
                c_str_p,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(_MutatedBatch),
            ]
            lib.fc_batch_mutate.restype = ctypes.c_int

        if hasattr(lib, "fc_batch_tier1_featurize"):
            lib.fc_batch_tier1_featurize.argtypes = [
                ctypes.c_int,
                c_str_p,
                ctypes.c_int,
                c_f64_p,
                ctypes.c_int,
                c_i32_p,
                ctypes.POINTER(c_u16_p),
                ctypes.POINTER(c_u16_p),
                c_i64_p,
                c_u8_p,
                c_u8_p,
                ctypes.c_char_p,
                c_f64_p,
            ]
            lib.fc_batch_tier1_featurize.restype = ctypes.c_int

        if hasattr(lib, "fc_batch_mutate_and_featurize"):
            lib.fc_free_mutated_tier1_batch.argtypes = [ctypes.POINTER(_MutatedTier1Batch)]
            lib.fc_free_mutated_tier1_batch.restype = None

            lib.fc_batch_mutate_and_featurize.argtypes = [
                ctypes.c_int,
                c_str_p,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                c_f64_p,
                ctypes.c_int,
                ctypes.POINTER(_MutatedTier1Batch),
            ]
            lib.fc_batch_mutate_and_featurize.restype = ctypes.c_int

        if hasattr(lib, "fc_score_fp5286_packed"):
            lib.fc_score_fp5286_packed.argtypes = [
                ctypes.c_int,
                c_u8_p,
                ctypes.c_int,
                c_f64_p,
                c_f64_p,
                ctypes.c_int,
            ]
            lib.fc_score_fp5286_packed.restype = ctypes.c_int

        _LIB = lib
        _LIB_PATH = so_path
        _LOAD_FAILED_PATH = None
        return lib


def native_available() -> bool:
    return find_native_path() is not None


def is_available() -> bool:
    """Return True when `_fast_chem_native.so` is present, not disabled, and actually loadable via `dlopen`."""
    if _is_disabled():
        return False
    so_path = find_native_path()
    if so_path is None:
        return False
    if _LIB is not None and _LIB_PATH == so_path:
        return True
    if _LOAD_FAILED_PATH == str(so_path):
        return False
    try:
        load_native()
        return True
    except Exception:  # noqa: BLE001
        return False


def _encode_smiles(smiles: Sequence[str | None]) -> tuple[Any, list[bytes]]:
    n = len(smiles)
    b_list = [s.encode("utf-8") if isinstance(s, str) else b"" for s in smiles]
    arr = (ctypes.c_char_p * n)(*b_list)
    return arr, b_list


def _decode_fixed_keys(buf: ctypes.Array, n: int) -> list[str | None]:
    raw = buf.raw
    out: list[str | None] = []
    for i in range(n):
        chunk = raw[i * 15 : i * 15 + 14]
        z = chunk.find(b"\x00")
        if z >= 0:
            chunk = chunk[:z]
        out.append(chunk.decode("ascii") if chunk else None)
    return out


def _unpack_flat_graphs(
    fb: _FlatGraphBatch,
    n: int,
    multi_hop_max_dist: int,
    fp16_x: bool,
) -> list[dict[str, Any] | None]:
    if n == 0:
        return []
    num_atoms = np.ctypeslib.as_array(fb.num_atoms, shape=(n,))
    num_bonds = np.ctypeslib.as_array(fb.num_bonds, shape=(n,))
    x_off = np.ctypeslib.as_array(fb.x_off, shape=(n + 1,))
    sp_off = np.ctypeslib.as_array(fb.sp_off, shape=(n + 1,))
    bf_off = np.ctypeslib.as_array(fb.bf_off, shape=(n + 1,))
    pe_off = np.ctypeslib.as_array(fb.pe_off, shape=(n + 1,))

    tot_a = int(x_off[n])
    tot_sp = int(sp_off[n])
    tot_bf = int(bf_off[n])
    tot_pe = int(pe_off[n])

    x_all = np.ctypeslib.as_array(fb.x_data, shape=(tot_a, NODE_FEAT_DIM)) if tot_a else np.zeros((0, NODE_FEAT_DIM), np.float32)
    deg_all = np.ctypeslib.as_array(fb.deg_data, shape=(tot_a,)) if tot_a else np.zeros((0,), np.uint8)
    sp_all = np.ctypeslib.as_array(fb.sp_data, shape=(tot_sp,)) if tot_sp else np.zeros((0,), np.int16)
    bf_all = np.ctypeslib.as_array(fb.bf_data, shape=(tot_bf, EDGE_FEAT_DIM)) if tot_bf else np.zeros((0, EDGE_FEAT_DIM), np.float32)
    pe_all = np.ctypeslib.as_array(fb.pe_data, shape=(tot_pe,)) if tot_pe else np.zeros((0,), np.int16)

    out: list[dict[str, Any] | None] = []
    for i in range(n):
        na = int(num_atoms[i])
        if na == 0:
            out.append(None)
            continue
        nb = int(num_bonds[i])
        xa, xb = int(x_off[i]), int(x_off[i + 1])
        sa, sb = int(sp_off[i]), int(sp_off[i + 1])
        ba, bb = int(bf_off[i]), int(bf_off[i + 1])
        pa, pb = int(pe_off[i]), int(pe_off[i + 1])

        x_arr = x_all[xa:xb].astype(np.float16 if fp16_x else np.float32, copy=True)
        deg_arr = deg_all[xa:xb].copy()
        sp_arr = sp_all[sa:sb].reshape(na, na).copy()
        bf_arr = bf_all[ba:bb].copy()
        pei_dtype = np.uint8 if nb < 255 else np.int16
        pe_arr = pe_all[pa:pb].reshape(na, na, multi_hop_max_dist).astype(pei_dtype, copy=True)

        out.append(
            {
                "x": x_arr,
                "degree": deg_arr,
                "spatial_pos": sp_arr,
                "bond_feats": bf_arr,
                "path_edge_idx": pe_arr,
                "num_atoms": na,
            }
        )
    return out


def batch_competition_keys(smiles: Sequence[str | None], *, n_threads: int | None = None) -> list[str | None]:
    """Compute exact `competition_key` (`InChIKey[:14]` of canonical tautomer) for a batch of SMILES."""
    n = len(smiles)
    if n == 0:
        return []
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    out_buf = ctypes.create_string_buffer(n * 15)
    rc = lib.fc_batch_compkey(n, c_arr, out_buf, default_n_threads(n_threads))
    _check_native_rc(int(rc), "fc_batch_compkey")
    return _decode_fixed_keys(out_buf, n)


def batch_ens4_fingerprints(
    smiles: Sequence[str | None], *, n_threads: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact `ens4` Morgan-4096 (r=2, countSimulation=True) sparse CSR `(lens, idx, cnt)`."""
    n = len(smiles)
    if n == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    lens = np.empty(n, dtype=np.int32)
    idx_ptr = ctypes.POINTER(ctypes.c_uint16)()
    cnt_ptr = ctypes.POINTER(ctypes.c_uint16)()
    tot_nnz = ctypes.c_int64(0)
    rc = lib.fc_batch_ens4(
        n,
        c_arr,
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(idx_ptr),
        ctypes.byref(cnt_ptr),
        ctypes.byref(tot_nnz),
        default_n_threads(n_threads),
    )
    try:
        _check_native_rc(int(rc), "fc_batch_ens4")
        nnz = int(tot_nnz.value)
        if nnz > 0:
            idx = np.ctypeslib.as_array(idx_ptr, shape=(nnz,)).copy()
            cnt = np.ctypeslib.as_array(cnt_ptr, shape=(nnz,)).copy()
        else:
            idx = np.zeros(0, np.uint16)
            cnt = np.zeros(0, np.uint16)
    finally:
        if idx_ptr:
            lib.fc_free_ptr(idx_ptr)
        if cnt_ptr:
            lib.fc_free_ptr(cnt_ptr)
    return lens, idx, cnt


def batch_fp5286(smiles: Sequence[str | None], *, n_threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact W13-C1 stereo-stripped 5,286-bit packed FP `(packed[N, 661] uint8 LE, ok[N] bool)`."""
    n = len(smiles)
    if n == 0:
        return np.zeros((0, FP5286_PACKED_BYTES), np.uint8), np.zeros(0, bool)
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    packed = np.empty((n, FP5286_PACKED_BYTES), dtype=np.uint8)
    ok = np.empty(n, dtype=np.uint8)
    rc = lib.fc_batch_fp5286(
        n,
        c_arr,
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        default_n_threads(n_threads),
    )
    _check_native_rc(int(rc), "fc_batch_fp5286")
    return packed, ok.astype(bool)


def batch_anacross_chem(smiles: Sequence[str | None], *, n_threads: int | None = None) -> dict[str, Any]:
    """Compute exact F7-AnaCross stereo-free chemistry table (`ok, mass, elem, fp1, fp2, fp3, fpm, ik14`)."""
    n = len(smiles)
    if n == 0:
        return {
            "ok": np.zeros(0, bool),
            "mass": np.zeros(0, np.float64),
            "elem": np.zeros((0, 7), np.int16),
            "fp1": np.zeros((0, ANACROSS_FP_BYTES), np.uint8),
            "fp2": np.zeros((0, ANACROSS_FP_BYTES), np.uint8),
            "fp3": np.zeros((0, ANACROSS_FP_BYTES), np.uint8),
            "fpm": np.zeros((0, ANACROSS_FP_BYTES), np.uint8),
            "ik14": [],
        }
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    ok = np.empty(n, dtype=np.uint8)
    mass = np.empty(n, dtype=np.float64)
    elem = np.empty((n, 7), dtype=np.int16)
    fp1 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    fp2 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    fp3 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    fpm = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    ik_buf = ctypes.create_string_buffer(n * 15)
    rc = lib.fc_batch_anacross(
        n,
        c_arr,
        ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        elem.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        fp1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fp2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fp3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ik_buf,
        default_n_threads(n_threads),
    )
    _check_native_rc(int(rc), "fc_batch_anacross")
    ik14 = [k if k is not None else "" for k in _decode_fixed_keys(ik_buf, n)]
    return {
        "ok": ok.astype(bool),
        "mass": mass,
        "elem": elem,
        "fp1": fp1,
        "fp2": fp2,
        "fp3": fp3,
        "fpm": fpm,
        "ik14": ik14,
    }


def batch_compact_graphs(
    smiles: Sequence[str | None],
    *,
    strip_stereo: bool = False,
    multi_hop_max_dist: int = 10,
    spatial_pos_max: int = 1024,
    fp16_x: bool = True,
    n_threads: int | None = None,
) -> list[dict[str, Any] | None]:
    """Compute exact GLACIER v2 / FLARE / W13-C1 compact molecular graphs for a batch of SMILES."""
    n = len(smiles)
    if n == 0:
        return []
    multi_hop_max_dist = max(0, int(multi_hop_max_dist))
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    fb = _FlatGraphBatch()
    rc = lib.fc_batch_graphs(
        n,
        c_arr,
        1 if strip_stereo else 0,
        int(multi_hop_max_dist),
        int(spatial_pos_max),
        default_n_threads(n_threads),
        ctypes.byref(fb),
    )
    try:
        _check_native_rc(int(rc), "fc_batch_graphs")
        return _unpack_flat_graphs(fb, n, multi_hop_max_dist, fp16_x)
    finally:
        lib.fc_free_graph_batch(ctypes.byref(fb))


def has_tier1_native() -> bool:
    """Return True when `_fast_chem_native.so` is loaded and exports the Tier-1 mutator/featurizer ABI."""
    if not is_available():
        return False
    try:
        lib = load_native()
    except Exception:  # noqa: BLE001
        return False
    return all(
        hasattr(lib, sym)
        for sym in (
            "fc_batch_mutate",
            "fc_batch_tier1_featurize",
            "fc_batch_mutate_and_featurize",
            "fc_score_fp5286_packed",
        )
    )


def _unpack_smiles_buf(buf_ptr: Any, off_ptr: Any, count: int) -> list[str]:
    if count <= 0:
        return []
    offs = np.ctypeslib.as_array(off_ptr, shape=(count + 1,))
    total = int(offs[count])
    if total == 0:
        return [""] * count
    raw = ctypes.string_at(buf_ptr, total)
    return [raw[int(offs[i]) : int(offs[i + 1])].decode("utf-8") for i in range(count)]


def _decode_comp_keys_ptr(ptr: Any, count: int) -> list[str | None]:
    if count <= 0 or not ptr:
        return []
    raw = ctypes.string_at(ptr, count * 15)
    out: list[str | None] = []
    for i in range(count):
        chunk = raw[i * 15 : i * 15 + 14]
        z = chunk.find(b"\x00")
        if z >= 0:
            chunk = chunk[:z]
        out.append(chunk.decode("ascii") if chunk else None)
    return out


def _check_native_rc(rc: int, fn_name: str) -> None:
    if rc == 0:
        return
    if rc == -12:
        raise MemoryError(f"{fn_name}: native allocation failed (OOM, rc={rc})")
    if rc == -22:
        raise ValueError(f"{fn_name}: invalid argument passed to native ABI (rc={rc})")
    if rc == -75:
        raise OverflowError(f"{fn_name}: native batch size overflow (rc={rc})")
    raise RuntimeError(f"{fn_name}: native execution failed (rc={rc})")


_C_INT32_MAX = 2_147_483_647


def _validate_mutator_limits(
    max_group: int,
    max_ring: int,
    carbonyl_reach: int,
    max_products_per_seed: int | None = None,
) -> tuple[int, int, int]:
    mg = int(max_group)
    mr = int(max_ring)
    cr = int(carbonyl_reach)
    if mg < 0:
        raise ValueError(f"max_group must be >= 0, got {max_group}")
    if mr < 0:
        raise ValueError(f"max_ring must be >= 0, got {max_ring}")
    if cr < 0:
        raise ValueError(f"carbonyl_reach must be >= 0, got {carbonyl_reach}")
    for name, val in (("max_group", mg), ("max_ring", mr), ("carbonyl_reach", cr)):
        if val > _C_INT32_MAX:
            raise OverflowError(f"{name} exceeds C int32 max ({_C_INT32_MAX}): {val}")
    if max_products_per_seed is not None:
        mp = int(max_products_per_seed)
        if mp > _C_INT32_MAX:
            raise OverflowError(f"max_products_per_seed exceeds C int32 max ({_C_INT32_MAX}): {mp}")
    return mg, mr, cr


def batch_mutate(
    seed_smiles: Sequence[str | None],
    *,
    moves: Sequence[str] | None = MUTATOR_MOVE_NAMES,
    max_products_per_seed: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
    dedup_across_seeds: bool = True,
    sort_output: bool = True,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Generate deterministic exact-formula stereo-free canonical unary neighbors for a batch of seed SMILES.

    Uses C++20/OpenMP native engine when available; cleanly falls back to pure Python RDKit otherwise.
    """
    n_seeds = len(seed_smiles)
    mask = moves_to_mask(moves)
    mg, mr, cr = _validate_mutator_limits(
        max_group, max_ring, carbonyl_reach, max_products_per_seed=max_products_per_seed
    )
    if n_seeds == 0 or max_products_per_seed <= 0 or mask == 0:
        return {
            "smiles": [],
            "seed_idx": np.zeros(0, dtype=np.int32),
            "move_id": np.zeros(0, dtype=np.uint8),
            "moves": [],
        }

    if has_tier1_native():
        lib = load_native()
        c_arr, _keep = _encode_smiles(seed_smiles)
        mb = _MutatedBatch()
        rc = lib.fc_batch_mutate(
            n_seeds,
            c_arr,
            ctypes.c_uint32(mask),
            int(max_products_per_seed),
            mg,
            mr,
            cr,
            1 if dedup_across_seeds else 0,
            1 if sort_output else 0,
            default_n_threads(n_threads),
            ctypes.byref(mb),
        )
        try:
            _check_native_rc(int(rc), "fc_batch_mutate")
            count = int(mb.count)
            if count == 0:
                return {
                    "smiles": [],
                    "seed_idx": np.zeros(0, dtype=np.int32),
                    "move_id": np.zeros(0, dtype=np.uint8),
                    "moves": [],
                }
            smis = _unpack_smiles_buf(mb.smiles_buf, mb.smiles_off, count)
            seed_idx = np.ctypeslib.as_array(mb.seed_idx, shape=(count,)).copy()
            move_id = np.ctypeslib.as_array(mb.move_id, shape=(count,)).copy()
            move_names = [MUTATOR_MOVE_NAMES[int(mid)] for mid in move_id]
            return {
                "smiles": smis,
                "seed_idx": seed_idx,
                "move_id": move_id,
                "moves": move_names,
            }
        finally:
            lib.fc_free_mutated_batch(ctypes.byref(mb))

    from pipeline.tier1_fast.mutator import python_batch_mutate

    return python_batch_mutate(
        seed_smiles,
        moves=moves,
        max_products_per_seed=max_products_per_seed,
        max_group=mg,
        max_ring=mr,
        carbonyl_reach=cr,
        dedup_across_seeds=dedup_across_seeds,
        sort_output=sort_output,
    )


def batch_tier1_featurize(
    smiles: Sequence[str | None],
    *,
    include_compkey: bool = False,
    query_fp_logits: np.ndarray | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Single-parse Tier-1 featurizer emitting exact `ens4` CSR + `fp5286` packed (+ optional `compkey` / `h1`)."""
    n = len(smiles)
    q_arr: np.ndarray | None = None
    if query_fp_logits is not None:
        q_arr = np.ascontiguousarray(query_fp_logits, dtype=np.float64)
        if q_arr.shape != (5286,):
            raise ValueError(f"query_fp_logits must have shape (5286,), got {q_arr.shape}")

    if n == 0:
        return {
            "ens4": (np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)),
            "fp5286": (np.zeros((0, FP5286_PACKED_BYTES), np.uint8), np.zeros(0, bool)),
            "competition_keys": [] if include_compkey else None,
            "h1_scores": np.zeros(0, dtype=np.float64) if q_arr is not None else None,
        }

    if has_tier1_native():
        lib = load_native()
        c_arr, _keep = _encode_smiles(smiles)
        ens4_lens = np.empty(n, dtype=np.int32)
        ens4_idx_p = ctypes.POINTER(ctypes.c_uint16)()
        ens4_cnt_p = ctypes.POINTER(ctypes.c_uint16)()
        ens4_nnz = ctypes.c_int64(0)
        fp5286_packed = np.empty((n, FP5286_PACKED_BYTES), dtype=np.uint8)
        fp5286_ok = np.empty(n, dtype=np.uint8)
        comp_buf = ctypes.create_string_buffer(n * 15) if include_compkey else None
        h1_out = np.empty(n, dtype=np.float64) if q_arr is not None else None

        rc = lib.fc_batch_tier1_featurize(
            n,
            c_arr,
            1 if include_compkey else 0,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if q_arr is not None else None,
            default_n_threads(n_threads),
            ens4_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(ens4_idx_p),
            ctypes.byref(ens4_cnt_p),
            ctypes.byref(ens4_nnz),
            fp5286_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            fp5286_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            comp_buf,
            h1_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if h1_out is not None else None,
        )
        try:
            _check_native_rc(int(rc), "fc_batch_tier1_featurize")
            nnz = int(ens4_nnz.value)
            if nnz > 0:
                e_idx = np.ctypeslib.as_array(ens4_idx_p, shape=(nnz,)).copy()
                e_cnt = np.ctypeslib.as_array(ens4_cnt_p, shape=(nnz,)).copy()
            else:
                e_idx = np.zeros(0, dtype=np.uint16)
                e_cnt = np.zeros(0, dtype=np.uint16)
        finally:
            if ens4_idx_p:
                lib.fc_free_ptr(ens4_idx_p)
            if ens4_cnt_p:
                lib.fc_free_ptr(ens4_cnt_p)

        comp_keys = _decode_fixed_keys(comp_buf, n) if comp_buf is not None else None
        return {
            "ens4": (ens4_lens, e_idx, e_cnt),
            "fp5286": (fp5286_packed, fp5286_ok.astype(bool)),
            "competition_keys": comp_keys,
            "h1_scores": h1_out,
        }

    # Clean Python fallback when native library is disabled/unavailable
    from pipeline.formula_to_isomer.structures import competition_key
    from pipeline.isomer_rank.fingerprint import fingerprint as ens4_fp
    from pipeline.subformula_ranker.fp_targets import (
        compute_fp_5286,
        mol_from_smiles_stereo_free,
        pack_bits_5286,
        unpack_bits_5286,
    )

    lens = np.full(n, -1, dtype=np.int32)
    idx_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    packed = np.zeros((n, FP5286_PACKED_BYTES), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)
    comp_keys_fb: list[str | None] | None = [] if include_compkey else None

    for i, s in enumerate(smiles):
        if isinstance(s, str) and s:
            efp = ens4_fp(s)
            if efp is not None:
                lens[i] = len(efp[0])
                idx_parts.append(efp[0])
                cnt_parts.append(efp[1])
            m_sf = mol_from_smiles_stereo_free(s)
            if m_sf is not None:
                packed[i] = pack_bits_5286(compute_fp_5286(m_sf))
                ok[i] = True
            if comp_keys_fb is not None:
                comp_keys_fb.append(competition_key(s))
        elif comp_keys_fb is not None:
            comp_keys_fb.append(None)

    e_idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.uint16)
    e_cnt = np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, dtype=np.uint16)
    h1_fb: np.ndarray | None = None
    if q_arr is not None:
        h1_fb = np.full(n, np.nan, dtype=np.float64)
        if ok.any():
            y = unpack_bits_5286(packed[ok]).astype(np.float64)
            h1_fb[ok] = y @ q_arr

    return {
        "ens4": (lens, e_idx, e_cnt),
        "fp5286": (packed, ok),
        "competition_keys": comp_keys_fb,
        "h1_scores": h1_fb,
    }


def batch_mutate_and_featurize(
    seed_smiles: Sequence[str | None],
    *,
    moves: Sequence[str] | None = MUTATOR_MOVE_NAMES,
    max_products_per_seed: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
    dedup_across_seeds: bool = True,
    sort_output: bool = True,
    include_compkey: bool = False,
    query_fp_logits: np.ndarray | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Fused C++20/OpenMP mutate + single-parse Tier-1 featurize (ens4 + fp5286 + optional compkey/h1).

    Avoids re-parsing mutated SMILES twice; cleanly falls back to Python RDKit when native `.so` is unavailable.
    """
    n_seeds = len(seed_smiles)
    mask = moves_to_mask(moves)
    mg, mr, cr = _validate_mutator_limits(
        max_group, max_ring, carbonyl_reach, max_products_per_seed=max_products_per_seed
    )
    q_arr: np.ndarray | None = None
    if query_fp_logits is not None:
        q_arr = np.ascontiguousarray(query_fp_logits, dtype=np.float64)
        if q_arr.shape != (5286,):
            raise ValueError(f"query_fp_logits must have shape (5286,), got {q_arr.shape}")

    if n_seeds == 0 or max_products_per_seed <= 0 or mask == 0:
        return {
            "smiles": [],
            "seed_idx": np.zeros(0, dtype=np.int32),
            "move_id": np.zeros(0, dtype=np.uint8),
            "moves": [],
            "ens4": (np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)),
            "fp5286": (np.zeros((0, FP5286_PACKED_BYTES), np.uint8), np.zeros(0, bool)),
            "competition_keys": [] if include_compkey else None,
            "h1_scores": np.zeros(0, dtype=np.float64) if q_arr is not None else None,
        }

    if has_tier1_native():
        lib = load_native()
        c_arr, _keep = _encode_smiles(seed_smiles)
        tb = _MutatedTier1Batch()
        rc = lib.fc_batch_mutate_and_featurize(
            n_seeds,
            c_arr,
            ctypes.c_uint32(mask),
            int(max_products_per_seed),
            mg,
            mr,
            cr,
            1 if dedup_across_seeds else 0,
            1 if sort_output else 0,
            1 if include_compkey else 0,
            q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if q_arr is not None else None,
            default_n_threads(n_threads),
            ctypes.byref(tb),
        )
        try:
            _check_native_rc(int(rc), "fc_batch_mutate_and_featurize")
            count = int(tb.count)
            if count == 0:
                return {
                    "smiles": [],
                    "seed_idx": np.zeros(0, dtype=np.int32),
                    "move_id": np.zeros(0, dtype=np.uint8),
                    "moves": [],
                    "ens4": (np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)),
                    "fp5286": (np.zeros((0, FP5286_PACKED_BYTES), np.uint8), np.zeros(0, bool)),
                    "competition_keys": [] if include_compkey else None,
                    "h1_scores": np.zeros(0, dtype=np.float64) if q_arr is not None else None,
                }
            smis = _unpack_smiles_buf(tb.smiles_buf, tb.smiles_off, count)
            seed_idx = np.ctypeslib.as_array(tb.seed_idx, shape=(count,)).copy()
            move_id = np.ctypeslib.as_array(tb.move_id, shape=(count,)).copy()
            move_names = [MUTATOR_MOVE_NAMES[int(mid)] for mid in move_id]
            e_lens = np.ctypeslib.as_array(tb.ens4_lens, shape=(count,)).copy()
            nnz = int(tb.ens4_total_nnz)
            if nnz > 0:
                e_idx = np.ctypeslib.as_array(tb.ens4_idx, shape=(nnz,)).copy()
                e_cnt = np.ctypeslib.as_array(tb.ens4_cnt, shape=(nnz,)).copy()
            else:
                e_idx = np.zeros(0, dtype=np.uint16)
                e_cnt = np.zeros(0, dtype=np.uint16)
            fp_packed = np.ctypeslib.as_array(tb.fp5286_packed, shape=(count, FP5286_PACKED_BYTES)).copy()
            fp_ok = np.ctypeslib.as_array(tb.fp5286_ok, shape=(count,)).astype(bool, copy=True)
            comp_keys = _decode_comp_keys_ptr(tb.comp_keys, count) if include_compkey else None
            h1_scores = (
                np.ctypeslib.as_array(tb.h1_scores, shape=(count,)).copy()
                if (q_arr is not None and tb.h1_scores)
                else None
            )
            return {
                "smiles": smis,
                "seed_idx": seed_idx,
                "move_id": move_id,
                "moves": move_names,
                "ens4": (e_lens, e_idx, e_cnt),
                "fp5286": (fp_packed, fp_ok),
                "competition_keys": comp_keys,
                "h1_scores": h1_scores,
            }
        finally:
            lib.fc_free_mutated_tier1_batch(ctypes.byref(tb))

    # Python fallback
    mut = batch_mutate(
        seed_smiles,
        moves=moves,
        max_products_per_seed=max_products_per_seed,
        max_group=max_group,
        max_ring=max_ring,
        carbonyl_reach=carbonyl_reach,
        dedup_across_seeds=dedup_across_seeds,
        sort_output=sort_output,
        n_threads=n_threads,
    )
    feat = batch_tier1_featurize(
        mut["smiles"],
        include_compkey=include_compkey,
        query_fp_logits=q_arr,
        n_threads=n_threads,
    )
    return {**mut, **feat}


def score_fp5286_packed(
    fp5286_packed: np.ndarray,
    query_fp_logits: np.ndarray,
    *,
    n_threads: int | None = None,
) -> np.ndarray:
    """Compute packed `fp5286` (N, 661) uint8 LE dot product against `query_fp_logits` (5286,) or (Q, 5286).

    Uses C++20/OpenMP hardware `tzcnt` bit-scan when native `.so` is available (zero dense unpack allocation).
    """
    packed = np.ascontiguousarray(fp5286_packed, dtype=np.uint8)
    if packed.ndim != 2 or packed.shape[1] != FP5286_PACKED_BYTES:
        raise ValueError(f"fp5286_packed must have shape (N, 661), got {packed.shape}")
    q_in = np.asarray(query_fp_logits, dtype=np.float64)
    squeeze_1d = q_in.ndim == 1
    q_2d = np.ascontiguousarray(q_in[None, :] if squeeze_1d else q_in, dtype=np.float64)
    if q_2d.ndim != 2 or q_2d.shape[1] != 5286:
        raise ValueError(f"query_fp_logits must have shape (5286,) or (Q, 5286), got {q_in.shape}")

    n = packed.shape[0]
    nq = q_2d.shape[0]
    if n == 0 or nq == 0:
        out = np.zeros((nq, n), dtype=np.float64)
        return out[0] if squeeze_1d else out

    if has_tier1_native():
        lib = load_native()
        out = np.empty((nq, n), dtype=np.float64)
        rc = lib.fc_score_fp5286_packed(
            n,
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nq,
            q_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            default_n_threads(n_threads),
        )
        _check_native_rc(int(rc), "fc_score_fp5286_packed")
        return out[0] if squeeze_1d else out

    from pipeline.subformula_ranker.fp_targets import unpack_bits_5286

    y = unpack_bits_5286(packed).astype(np.float64)
    out = q_2d @ y.T
    return out[0] if squeeze_1d else out


def batch_featurize_all(
    smiles: Sequence[str | None],
    *,
    strip_stereo_graph: bool = False,
    multi_hop_max_dist: int = 10,
    spatial_pos_max: int = 1024,
    fp16_x: bool = True,
    include_compkey: bool = True,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Single-parse unified 0.494 featurizer: parses each SMILES once and emits all 5 outputs."""
    n = len(smiles)
    if n == 0:
        return {
            "graphs": [],
            "ens4": (np.zeros(0, np.int32), np.zeros(0, np.uint16), np.zeros(0, np.uint16)),
            "fp5286": (np.zeros((0, FP5286_PACKED_BYTES), np.uint8), np.zeros(0, bool)),
            "anacross": batch_anacross_chem([]),
            "competition_keys": [],
        }
    multi_hop_max_dist = max(0, int(multi_hop_max_dist))
    lib = load_native()
    c_arr, _keep = _encode_smiles(smiles)
    fb = _FlatGraphBatch()
    ens4_lens = np.empty(n, dtype=np.int32)
    ens4_idx_p = ctypes.POINTER(ctypes.c_uint16)()
    ens4_cnt_p = ctypes.POINTER(ctypes.c_uint16)()
    ens4_nnz = ctypes.c_int64(0)

    fp5286_packed = np.empty((n, FP5286_PACKED_BYTES), dtype=np.uint8)
    fp5286_ok = np.empty(n, dtype=np.uint8)

    ana_ok = np.empty(n, dtype=np.uint8)
    ana_mass = np.empty(n, dtype=np.float64)
    ana_elem = np.empty((n, 7), dtype=np.int16)
    ana_fp1 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    ana_fp2 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    ana_fp3 = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    ana_fpm = np.empty((n, ANACROSS_FP_BYTES), dtype=np.uint8)
    ana_ik_buf = ctypes.create_string_buffer(n * 15)
    comp_key_buf = ctypes.create_string_buffer(n * 15)

    rc = lib.fc_batch_all(
        n,
        c_arr,
        1 if strip_stereo_graph else 0,
        int(multi_hop_max_dist),
        int(spatial_pos_max),
        1 if include_compkey else 0,
        default_n_threads(n_threads),
        ctypes.byref(fb),
        ens4_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(ens4_idx_p),
        ctypes.byref(ens4_cnt_p),
        ctypes.byref(ens4_nnz),
        fp5286_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fp5286_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ana_elem.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        ana_fp1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_fp2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_fp3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_fpm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ana_ik_buf,
        comp_key_buf,
    )
    try:
        _check_native_rc(int(rc), "fc_batch_all")
        graphs = _unpack_flat_graphs(fb, n, multi_hop_max_dist, fp16_x)
        nnz = int(ens4_nnz.value)
        if nnz > 0:
            e_idx = np.ctypeslib.as_array(ens4_idx_p, shape=(nnz,)).copy()
            e_cnt = np.ctypeslib.as_array(ens4_cnt_p, shape=(nnz,)).copy()
        else:
            e_idx = np.zeros(0, np.uint16)
            e_cnt = np.zeros(0, np.uint16)
    finally:
        lib.fc_free_graph_batch(ctypes.byref(fb))
        if ens4_idx_p:
            lib.fc_free_ptr(ens4_idx_p)
        if ens4_cnt_p:
            lib.fc_free_ptr(ens4_cnt_p)

    ana_ik14 = [k if k is not None else "" for k in _decode_fixed_keys(ana_ik_buf, n)]
    comp_keys = _decode_fixed_keys(comp_key_buf, n)
    return {
        "graphs": graphs,
        "ens4": (ens4_lens, e_idx, e_cnt),
        "fp5286": (fp5286_packed, fp5286_ok.astype(bool)),
        "anacross": {
            "ok": ana_ok.astype(bool),
            "mass": ana_mass,
            "elem": ana_elem,
            "fp1": ana_fp1,
            "fp2": ana_fp2,
            "fp3": ana_fp3,
            "fpm": ana_fpm,
            "ik14": ana_ik14,
        },
        "competition_keys": comp_keys,
    }
