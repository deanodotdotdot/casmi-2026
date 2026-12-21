"""Accelerated W1-A v2 search engine: C++20/OpenMP Tier-1 + multi-verifier guide + 0.494 4-verifier stack.

Key guarantees:
  1. ZERO `fork()` after CUDA: C++20/OpenMP unary moves (`pipeline.tier1_fast.mutator.mutate_seeds`),
     in-process budgeted genetic crossover (`pipeline.glacier_search.operators.crossover_exact_formula`),
     and `Tier1FastScorer` single-parse fused `ens4` + `W13-C1 h1_bce` scoring.
  2. Strict exact-formula & zero-stereo invariants on all generated candidates.
  3. Diversity-aware parent selection (`top-24` + `top-8` diverse with Tanimoto < 0.75) to avoid mode collapse.
  4. Multi-verifier Tier-2 search guide (`fast_3verif` default using frozen 0.494 weights, `glacier_h2` ablation,
     or `custom` non-negative weights override).
  5. Exact frozen `0.494` 4-verifier stack (`combiner_v2` + `W13-C1 h1_frac=0.25` + 2-seed `F7-AnaCross w=0.25`,
     exact `stdR == 1.0`, `0%` prior shrinkage).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import contextlib
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

import numpy as np
import torch

from pipeline import fast_chem
from pipeline.glacier_search import common as C
from pipeline.glacier_search import operators as OP
from pipeline.tier1_fast.mutator import ALL_UNARY_MOVES, mutate_seeds
from pipeline.tier1_fast.scorer import Tier1FastScorer, select_union_75_25

ROOT = Path(__file__).resolve().parents[2]
COMBINER_V2_PATH = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

FLARE_V1_REL = "flare/flare_v1_last.pt"
FLARE_V2_REL = "flare/flare_v2_ema.pt"
ANACROSS_SEED1_REL = "orth_anacross/anacross_seed1.pt"
ANACROSS_SEED2_REL = "orth_anacross/anacross_seed2.pt"
ANACROSS_REF_STRUCTS_REL = "orth_anacross/ref_structs_v1.parquet"
ANACROSS_REF_META_REL = "orth_anacross/ref_meta.npz"

ALLOWED_GUIDE_CHANNELS: tuple[str, ...] = (
    "ens4",
    "glacier_v2",
    "flare_v2",
    "w13c1_h2",
    "w13c1_h1_bce",
)


def parse_guide_weights(raw: str | Mapping[str, float] | None) -> dict[str, float] | None:
    """Parse & validate `--guide-weights` (JSON object or `k=v,k=v` string) against allowed channels & `w >= 0`."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        parsed: dict[str, Any] = dict(raw)
    else:
        s = str(raw).strip()
        if not s:
            return None
        if s.startswith("{"):
            obj = json.loads(s)
            if not isinstance(obj, dict):
                raise ValueError(f"guide_weights JSON must be an object, got {type(obj).__name__}")
            parsed = obj
        else:
            parsed = {}
            for tok in s.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "=" not in tok:
                    raise ValueError(f"guide_weights entry {tok!r} must be KEY=VALUE or a JSON dict")
                k, v = tok.split("=", 1)
                parsed[k.strip()] = float(v.strip())
    if not parsed:
        raise ValueError("guide_weights must not be empty")
    out: dict[str, float] = {}
    for k, v_raw in parsed.items():
        if k not in ALLOWED_GUIDE_CHANNELS:
            raise ValueError(f"Unknown guide channel {k!r}; allowed: {ALLOWED_GUIDE_CHANNELS}")
        v = float(v_raw)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"Guide weight for {k!r} must be finite and >= 0, got {v_raw!r}")
        out[str(k)] = v
    if sum(out.values()) <= 0.0:
        raise ValueError("At least one guide weight must be > 0")
    return out


FORBIDDEN_READ_TOKENS: tuple[str, ...] = (
    "casmi",
    "sealed_1_3",
    "external_check",
    "final_slice_t1_outcome",
)


class ReadGuard:
    """Strict path guard refusing CASMI / sealed_1_3 / external_check reads and logging all opened paths."""

    def __init__(self, *, allow_protected_file: bool = False) -> None:
        self.allow_protected_file = bool(allow_protected_file)
        self.reads: list[dict[str, Any]] = []
        self.refused: list[str] = []

    def check(self, path: str | Path, *, kind: str = "read", hash_file: bool = False) -> Path:
        p = Path(path)
        low = str(p).lower()
        if any(tok in low for tok in FORBIDDEN_READ_TOKENS):
            self.refused.append(str(p))
            raise PermissionError(f"ReadGuard refused locked path: {p}")
        if not self.allow_protected_file and "final_slice_t1.txt" in low:
            self.refused.append(str(p))
            raise PermissionError(f"ReadGuard refused direct read of final_slice_t1.txt: {p}")
        rec: dict[str, Any] = {
            "path": str(p),
            "kind": str(kind),
            "exists": p.is_file(),
            "bytes": int(p.stat().st_size) if p.is_file() else None,
        }
        if hash_file and p.is_file():
            rec["sha256"] = C.sha256_file(p)
        self.reads.append(rec)
        return p

    def summary(self) -> dict[str, Any]:
        return {
            "schema": "w16_w1a_v2_read_guard/v1",
            "n_reads": len(self.reads),
            "n_refused": len(self.refused),
            "casmi_files_read": 0,
            "sealed_1_3_read": 0,
            "external_check_read": 0,
            "refused": list(self.refused),
            "reads": list(self.reads),
        }

    def save(self, path: str | Path) -> None:
        C.dump_json(path, self.summary())


def ensure_native_fast_chem(*, auto_build: bool = True, log=C.log) -> dict[str, Any]:
    """Check `fast_chem` native library; optionally auto-build once on Colab VM with fail-safe fallback."""
    t0 = time.time()
    avail_before = bool(fast_chem.is_available())
    tier1_before = bool(fast_chem.has_tier1_native()) if avail_before else False
    info: dict[str, Any] = {
        "native_available_before": avail_before,
        "tier1_native_before": tier1_before,
        "build_attempted": False,
        "build_ok": False,
        "build_error": None,
        "native_available": avail_before,
        "tier1_native": tier1_before,
        "seconds": 0.0,
    }
    if avail_before and tier1_before:
        return info
    if not auto_build:
        return info

    build_script = ROOT / "pipeline" / "fast_chem" / "build_native.py"
    if not build_script.is_file():
        info["build_error"] = f"missing build script: {build_script}"
        return info

    info["build_attempted"] = True
    log("fast_chem native library unavailable or missing Tier-1 symbols; attempting one-time native build...")
    try:
        proc = subprocess.run(
            [sys.executable, str(build_script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode == 0:
            fast_chem.reset_load_cache()
            avail_after = bool(fast_chem.native_available())
            tier1_after = bool(fast_chem.has_tier1_native()) if avail_after else False
            info["build_ok"] = avail_after and tier1_after
            info["native_available"] = avail_after
            info["tier1_native"] = tier1_after
            if not info["build_ok"]:
                info["build_error"] = "build exited 0 but native library still failed to load"
        else:
            tail = (proc.stderr or proc.stdout or "")[-500:]
            info["build_error"] = f"rc={proc.returncode}: {tail}"
    except Exception as exc:  # noqa: BLE001
        info["build_error"] = f"{type(exc).__name__}: {exc}"
    info["seconds"] = round(time.time() - t0, 2)
    log(
        f"fast_chem native check done: native_available={info['native_available']} "
        f"tier1_native={info['tier1_native']} build_ok={info['build_ok']} ({info['seconds']}s)"
    )
    return info


def _pick_cuda_precision(device: str) -> str:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return "fp32"
    try:
        if torch.cuda.is_bf16_supported():
            return "bf16"
    except Exception:  # noqa: BLE001
        pass
    return "fp16"


_WORKER_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def atomic_dump_json(path: str | Path, obj: Any) -> None:
    """Atomic JSON write with PID+UUID unique temp filename so concurrent sessions never race on `.tmp`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=C._json_default) + "\n")
        os.replace(tmp, p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        raise


def _spawn_worker_init() -> None:
    """Initializer for pre-CUDA `spawn` workers: enforce 1 thread everywhere, quiet RDKit, ZERO CUDA."""
    for k in _WORKER_THREAD_ENV_KEYS:
        os.environ[k] = "1"
    try:
        import torch as _t

        _t.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:  # noqa: BLE001
        pass


def _worker_barrier_probe(slot: int, barrier: Any, timeout_s: float = 30.0) -> dict[str, Any]:
    """Genuine all-worker startup barrier task verifying every worker is spawned concurrently with 1 thread."""
    import torch as _t

    if barrier is not None:
        barrier.wait(timeout=float(timeout_s))
    _t.set_num_threads(1)
    # Trigger OpenBLAS/MKL initialization (tiny dot) so threadpoolctl reports active BLAS thread pools
    _ = float(np.dot(np.ones(4, dtype=np.float64), np.ones(4, dtype=np.float64)))
    blas_threads: int | None = None
    tpc_avail = False
    try:
        import threadpoolctl

        tpc_avail = True
        infos = threadpoolctl.threadpool_info()
        if infos:
            blas_threads = max(int(i.get("num_threads", 1)) for i in infos)
    except Exception:  # noqa: BLE001
        blas_threads = None
    if blas_threads is None:
        # Fallback: direct ctypes query of openblas_get_num_threads() if OpenBLAS is loaded
        try:
            import ctypes

            lib = ctypes.CDLL(None)
            fn = getattr(lib, "openblas_get_num_threads", None)
            if fn is not None:
                fn.restype = ctypes.c_int
                blas_threads = int(fn())
        except Exception:  # noqa: BLE001
            blas_threads = None
    return {
        "slot": int(slot),
        "pid": int(os.getpid()),
        "omp_env": os.environ.get("OMP_NUM_THREADS"),
        "openblas_env": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_env": os.environ.get("MKL_NUM_THREADS"),
        "numexpr_env": os.environ.get("NUMEXPR_NUM_THREADS"),
        "torch_threads": int(_t.get_num_threads()),
        "blas_threads": blas_threads,
        "threadpoolctl_available": bool(tpc_avail),
    }


def validate_worker_probe(probes: Sequence[Mapping[str, Any]], expected_workers: int) -> None:
    """Fail-closed validation of `PreCudaSpawnPool` startup barrier probes (distinct PIDs + 1-thread cap)."""
    exp = int(expected_workers)
    if len(probes) != exp:
        raise RuntimeError(f"PreCudaSpawnPool barrier returned {len(probes)} probes, expected {exp}")
    pids = {int(p["pid"]) for p in probes}
    if len(pids) != exp:
        raise RuntimeError(
            f"PreCudaSpawnPool barrier started only {len(pids)} distinct worker PIDs, expected {exp} "
            f"(pids={sorted(pids)})"
        )
    for p in probes:
        for k in ("omp_env", "openblas_env", "mkl_env", "numexpr_env"):
            if str(p.get(k)) != "1":
                raise RuntimeError(f"PreCudaSpawnPool worker pid={p.get('pid')} has {k}={p.get(k)!r} != '1'")
        t_thr = int(p.get("torch_threads", 0))
        if t_thr != 1:
            raise RuntimeError(f"PreCudaSpawnPool worker pid={p.get('pid')} has torch_threads={t_thr} != 1")
        b_thr = p.get("blas_threads")
        if b_thr is None:
            raise RuntimeError(
                f"PreCudaSpawnPool worker pid={p.get('pid')} failed to report blas_threads "
                "(install threadpoolctl or ensure OpenBLAS thread query is available)"
            )
        if int(b_thr) > 1:
            raise RuntimeError(f"PreCudaSpawnPool worker pid={p.get('pid')} has blas_threads={b_thr} > 1")


def _worker_glacier_features_chunk(args: tuple[list[str], bool]) -> list[dict[str, Any]]:
    """Compute `timstof.features_of` on a chunk of SMILES in a `spawn` worker (zero CUDA)."""
    from pipeline.glacier import timstof

    smiles_chunk, compact_edge_input = args
    return [timstof.features_of(s, compact_edge_input=compact_edge_input) for s in smiles_chunk]


def _worker_w13c1_smiles_chunk(smiles_chunk: list[str]) -> list[tuple[str, dict[str, Any] | None, np.ndarray | None]]:
    """Compute W13-C1 compact graph (`fp16_x=True`) + packed `fp5286` on a chunk in a `spawn` worker."""
    from pipeline.flare.graph_data import featurize_compact_graph
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    from pipeline.subformula_ranker.scorer import _pack_fp5286

    out: list[tuple[str, dict[str, Any] | None, np.ndarray | None]] = []
    for smi in smiles_chunk:
        if not smi:
            out.append((smi, None, None))
            continue
        g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
        if g is None:
            out.append((smi, None, None))
            continue
        fp_packed = _pack_fp5286(compute_fp_5286(smi))
        out.append((smi, g, fp_packed))
    return out


def _worker_anacross_chem_chunk(smiles_chunk: list[str]) -> list[tuple[str, dict[str, Any] | None]]:
    """Compute `orth_anacross.common.chem_record` on a chunk of SMILES in a `spawn` worker."""
    from pipeline.orth_anacross import common as AC

    return [(smi, AC.chem_record(smi)) for smi in smiles_chunk]


def _worker_mutate_seeds_chunk(
    args: tuple[list[tuple[int, str]], tuple[str, ...], int, int, int, int],
) -> list[tuple[str, int, int]]:
    """Run `python_expand_seed` on a chunk of `(seed_idx, smi)` pairs in a `spawn` worker (zero CUDA)."""
    from pipeline import fast_chem as fc
    from pipeline.tier1_fast.mutator import python_expand_seed

    items, moves, max_products, max_group, max_ring, carbonyl_reach = args
    recs: list[tuple[str, int, int]] = []
    for s_idx, smi in items:
        prods = python_expand_seed(
            smi,
            moves=moves,
            max_products=max_products,
            max_group=max_group,
            max_ring=max_ring,
            carbonyl_reach=carbonyl_reach,
        )
        for p_smi, mv_name in prods:
            recs.append((p_smi, int(s_idx), int(fc.MUTATOR_MOVE_TO_ID[mv_name])))
    return recs


def _worker_tier1_featurize_chunk(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run bit-exact Python Tier-1 featurization (`ens4` CSR + `fp5286` packed) on a chunk (zero CUDA)."""
    from pipeline import fast_chem as fc

    feat = fc.batch_tier1_featurize(smiles_chunk, include_compkey=False, query_fp_logits=None, n_threads=1)
    lens, idx, cnt = feat["ens4"]
    fp_packed, fp_ok = feat["fp5286"]
    return lens, idx, cnt, fp_packed, fp_ok


def _worker_compkey_chunk(smiles_chunk: list[str]) -> list[str | None]:
    """Compute exact `competition_key` (`TautomerEnumerator(200)` + `InChIKey[:14]`) on a chunk (zero CUDA)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out: list[str | None] = []
    for s in smiles_chunk:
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


def _worker_flare_graphs_chunk(args: tuple[list[str], bool]) -> list[dict[str, Any] | None]:
    """Featurize compact FLARE graphs on a chunk of SMILES in a `spawn` worker (zero CUDA)."""
    from pipeline.flare.graph_data import featurize_compact_graph

    smiles_chunk, strip_stereo = args
    return [featurize_compact_graph(s, strip_stereo=strip_stereo) for s in smiles_chunk]


class PreCudaSpawnPool:
    """Multi-core `spawn` `ProcessPoolExecutor` created BEFORE any CUDA initialization as a fast fallback
    when `_fast_chem_native.so` is unavailable (e.g. Colab Python 3.13 + pip RDKit without C++ headers).

    Preserves exact deterministic ordering and 0.0 bit-diff parity with the single-process Python fallback.
    """

    def __init__(self, max_workers: int, *, barrier_timeout_s: float = 30.0) -> None:
        self.max_workers = max(1, int(max_workers))
        self.worker_probe: list[dict[str, Any]] = []
        self._t_init = time.perf_counter()
        self._glacier_cum_mols = 0
        self._glacier_last_log_mols = 0
        self._glacier_last_log_t = self._t_init
        # Set 1-thread env vars in parent BEFORE spawning AND run a genuine all-worker Barrier
        # so ALL max_workers distinct PIDs start simultaneously BEFORE restoring parent env and BEFORE CUDA!
        saved_env = {k: os.environ.get(k) for k in _WORKER_THREAD_ENV_KEYS}
        for k in _WORKER_THREAD_ENV_KEYS:
            os.environ[k] = "1"
        self._pool: ProcessPoolExecutor | None = None
        try:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=ctx,
                initializer=_spawn_worker_init,
            )
            with ctx.Manager() as mgr:
                barrier = mgr.Barrier(self.max_workers)
                futs = [
                    self._pool.submit(_worker_barrier_probe, slot, barrier, float(barrier_timeout_s))
                    for slot in range(self.max_workers)
                ]
                self.worker_probe = [f.result(timeout=float(barrier_timeout_s) + 15.0) for f in futs]
            validate_worker_probe(self.worker_probe, self.max_workers)
        except Exception:
            self.close()
            raise
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=False)
            self._pool = None

    def __enter__(self) -> "PreCudaSpawnPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def mutate_seeds(
        self,
        seed_smiles: Sequence[str | None],
        *,
        moves: Sequence[str] | None = ALL_UNARY_MOVES,
        max_products_per_seed: int = 600,
        max_group: int = 12,
        max_ring: int = 7,
        carbonyl_reach: int = 2,
        dedup_across_seeds: bool = True,
        sort_output: bool = True,
    ) -> dict[str, Any]:
        """Parallel `spawn` equivalent of `python_batch_mutate` preserving exact deterministic ordering."""
        assert self._pool is not None
        n = len(seed_smiles)
        if n == 0:
            return {
                "smiles": [],
                "seed_idx": np.zeros(0, dtype=np.int32),
                "move_id": np.zeros(0, dtype=np.uint8),
                "moves": [],
            }
        mv_tuple = tuple(ALL_UNARY_MOVES if moves is None else moves)
        indexed = [(i, str(s or "")) for i, s in enumerate(seed_smiles)]
        chunk_sz = max(1, (n + self.max_workers * 2 - 1) // (self.max_workers * 2))
        tasks = [
            (indexed[i : i + chunk_sz], mv_tuple, int(max_products_per_seed), int(max_group), int(max_ring), int(carbonyl_reach))
            for i in range(0, n, chunk_sz)
        ]
        records: list[tuple[str, int, int]] = []
        global_seen: set[str] = set()
        for part in self._pool.map(_worker_mutate_seeds_chunk, tasks):
            for p_smi, s_idx, m_id in part:
                if dedup_across_seeds:
                    if p_smi in global_seen:
                        continue
                    global_seen.add(p_smi)
                records.append((p_smi, s_idx, m_id))
        if sort_output and len(records) > 1:
            records.sort(key=lambda r: r[0])
        if not records:
            return {
                "smiles": [],
                "seed_idx": np.zeros(0, dtype=np.int32),
                "move_id": np.zeros(0, dtype=np.uint8),
                "moves": [],
            }
        smis = [r[0] for r in records]
        seed_idx = np.array([r[1] for r in records], dtype=np.int32)
        move_id = np.array([r[2] for r in records], dtype=np.uint8)
        move_names = [fast_chem.MUTATOR_MOVE_NAMES[int(mid)] for mid in move_id]
        return {"smiles": smis, "seed_idx": seed_idx, "move_id": move_id, "moves": move_names}

    def featurize_tier1(self, smiles: Sequence[str | None]) -> dict[str, Any]:
        """Parallel `spawn` Tier-1 featurization (`ens4` CSR + `fp5286` packed) preserving exact input order."""
        assert self._pool is not None
        smis = [str(s or "") for s in smiles]
        n = len(smis)
        if n == 0:
            return {
                "ens4": (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)),
                "fp5286": (np.zeros((0, fast_chem.FP5286_PACKED_BYTES), dtype=np.uint8), np.zeros(0, dtype=bool)),
                "h1_scores": None,
            }
        if n < 32:
            return fast_chem.batch_tier1_featurize(smis, include_compkey=False, query_fp_logits=None, n_threads=1)
        chunk_sz = max(16, (n + self.max_workers * 2 - 1) // (self.max_workers * 2))
        chunks = [smis[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
        parts = list(self._pool.map(_worker_tier1_featurize_chunk, chunks))
        lens = np.concatenate([p[0] for p in parts], axis=0)
        idx = np.concatenate([p[1] for p in parts], axis=0)
        cnt = np.concatenate([p[2] for p in parts], axis=0)
        fp_packed = np.concatenate([p[3] for p in parts], axis=0)
        fp_ok = np.concatenate([p[4] for p in parts], axis=0)
        return {"ens4": (lens, idx, cnt), "fp5286": (fp_packed, fp_ok), "h1_scores": None}

    def batch_competition_keys(self, smiles: Sequence[str]) -> list[str | None]:
        """Parallel `spawn` exact `competition_key` computation preserving exact input order."""
        assert self._pool is not None
        smis = list(smiles)
        n = len(smis)
        if n == 0:
            return []
        if n < 16:
            return _worker_compkey_chunk(smis)
        chunk_sz = max(8, (n + self.max_workers * 2 - 1) // (self.max_workers * 2))
        chunks = [smis[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
        out: list[str | None] = []
        for part in self._pool.map(_worker_compkey_chunk, chunks):
            out.extend(part)
        return out

    def featurize_flare_graphs(self, smiles: Sequence[str], *, strip_stereo: bool = False) -> list[dict[str, Any] | None]:
        """Parallel `spawn` FLARE compact graph featurization preserving exact input order."""
        assert self._pool is not None
        smis = list(smiles)
        n = len(smis)
        if n == 0:
            return []
        if n < 16:
            return _worker_flare_graphs_chunk((smis, bool(strip_stereo)))
        chunk_sz = max(8, (n + self.max_workers * 2 - 1) // (self.max_workers * 2))
        tasks = [(smis[i : i + chunk_sz], bool(strip_stereo)) for i in range(0, n, chunk_sz)]
        out: list[dict[str, Any] | None] = []
        for part in self._pool.map(_worker_flare_graphs_chunk, tasks):
            out.extend(part)
        return out

    def _maybe_log_glacier_progress(self, added: int, log) -> None:
        self._glacier_cum_mols += int(added)
        if log is None:
            return
        now = time.perf_counter()
        if (
            self._glacier_cum_mols - self._glacier_last_log_mols >= 2000
            or (now - self._glacier_last_log_t >= 15.0 and self._glacier_cum_mols > self._glacier_last_log_mols)
        ):
            log(f"    [GLACIER feat mp] cumulative={self._glacier_cum_mols:,} mols (elapsed={now - self._t_init:.1f}s)")
            self._glacier_last_log_mols = self._glacier_cum_mols
            self._glacier_last_log_t = now

    def featurize_glacier_smiles(
        self,
        smiles: Sequence[str],
        *,
        compact_edge_input: bool = True,
        log=None,
    ) -> list[dict[str, Any]]:
        """Parallel `spawn` GLACIER v2 `timstof.features_of` preserving exact input order with cumulative progress."""
        assert self._pool is not None
        smis = list(smiles)
        n = len(smis)
        if n == 0:
            return []
        if n < 16:
            res = _worker_glacier_features_chunk((smis, bool(compact_edge_input)))
            self._maybe_log_glacier_progress(n, log)
            return res
        chunk_sz = max(8, min(64, (n + self.max_workers * 2 - 1) // (self.max_workers * 2)))
        tasks = [(smis[i : i + chunk_sz], bool(compact_edge_input)) for i in range(0, n, chunk_sz)]
        out: list[dict[str, Any]] = []
        for part in self._pool.map(_worker_glacier_features_chunk, tasks):
            out.extend(part)
            self._maybe_log_glacier_progress(len(part), log)
        return out

    def featurize_w13c1_smiles(
        self,
        smiles: Sequence[str],
        *,
        log=None,
    ) -> list[tuple[str, dict[str, Any] | None, np.ndarray | None]]:
        """Parallel `spawn` W13-C1 compact-graph + packed fp5286 featurization preserving exact input order."""
        assert self._pool is not None
        smis = list(smiles)
        n = len(smis)
        if n == 0:
            return []
        if n < 16:
            return _worker_w13c1_smiles_chunk(smis)
        chunk_sz = max(8, min(64, (n + self.max_workers * 2 - 1) // (self.max_workers * 2)))
        chunks = [smis[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
        out: list[tuple[str, dict[str, Any] | None, np.ndarray | None]] = []
        t0 = time.perf_counter()
        for ci, part in enumerate(self._pool.map(_worker_w13c1_smiles_chunk, chunks), 1):
            out.extend(part)
            if log is not None and n >= 500 and (ci % 10 == 0 or len(out) == n):
                log(f"    [W13-C1 feat mp] {len(out)}/{n} ({time.perf_counter() - t0:.1f}s)")
        return out

    def featurize_anacross_chem(
        self,
        smiles: Sequence[str],
        *,
        log=None,
    ) -> dict[str, dict[str, Any] | None]:
        """Parallel `spawn` AnaCross `chem_record` featurization with progress logging."""
        assert self._pool is not None
        smis = list(smiles)
        n = len(smis)
        if n == 0:
            return {}
        if n < 16:
            return dict(_worker_anacross_chem_chunk(smis))
        chunk_sz = max(16, min(256, (n + self.max_workers * 4 - 1) // (self.max_workers * 4)))
        chunks = [smis[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
        out: dict[str, dict[str, Any] | None] = {}
        t0 = time.perf_counter()
        for ci, part in enumerate(self._pool.map(_worker_anacross_chem_chunk, chunks), 1):
            for smi, rec in part:
                out[smi] = rec
            if log is not None and n >= 500 and (ci % 10 == 0 or len(out) == n):
                log(f"    [AnaCross chem mp] {len(out)}/{n} ({time.perf_counter() - t0:.1f}s)")
        return out


@contextlib.contextmanager
def glacier_mp_featurize_context(mp_pool: PreCudaSpawnPool | None, *, log=None) -> Iterator[None]:
    """Temporarily route `timstof.features_of_batch` through `PreCudaSpawnPool` when native `fast_chem` is absent."""
    if mp_pool is None or fast_chem.is_available():
        yield
        return
    from pipeline.glacier import timstof

    orig = timstof.features_of_batch

    def _mp_features_of_batch(
        smis: Sequence[str],
        compact_edge_input: bool = True,
        n_threads: int | None = None,
        *,
        canonicalized: bool = False,
    ):
        if fast_chem.is_available():
            return orig(smis, compact_edge_input=compact_edge_input, n_threads=n_threads, canonicalized=canonicalized)
        return mp_pool.featurize_glacier_smiles(smis, compact_edge_input=compact_edge_input, log=log)

    timstof.features_of_batch = _mp_features_of_batch
    try:
        yield
    finally:
        timstof.features_of_batch = orig


def prepopulate_w13c1_cache(
    w13_scorer: Any,
    smiles: Sequence[str],
    mp_pool: PreCudaSpawnPool | None,
    *,
    log=None,
) -> None:
    """Pre-populate `w13_scorer._smi_cache` using `PreCudaSpawnPool` when native `fast_chem` is unavailable."""
    if mp_pool is None or fast_chem.is_available() or not smiles:
        return
    missing = [s for s in dict.fromkeys(smiles) if s not in w13_scorer._smi_cache]
    if not missing:
        return
    from pipeline.amp_utils import amp_context, is_bit_exact
    from pipeline.flare.graph_data import collate_compact_graphs
    from pipeline.gpu_accel import LengthBucketPlanner, PinnedPrefetchLoader

    feated = mp_pool.featurize_w13c1_smiles(missing, log=log)
    valid_smis: list[str] = []
    valid_graphs: list[dict[str, Any]] = []
    valid_fps: list[np.ndarray] = []
    for smi, g, fp_packed in feated:
        if g is None or fp_packed is None:
            w13_scorer._smi_cache[smi] = None
        else:
            valid_smis.append(smi)
            valid_graphs.append(g)
            valid_fps.append(fp_packed)
    if not valid_graphs:
        return

    use_bucket = getattr(w13_scorer, "length_bucket", True) and (not is_bit_exact(getattr(w13_scorer, "bit_exact", None)))
    bs = int(getattr(w13_scorer, "mol_batch_size", 128))
    if use_bucket:
        batches = LengthBucketPlanner(
            lengths=[int(g["num_atoms"]) for g in valid_graphs],
            batch_size=bs,
            tie_breakers=valid_smis,
        ).batches
    else:
        batches = [list(range(i, min(i + bs, len(valid_graphs)))) for i in range(0, len(valid_graphs), bs)]

    def _collate(b_idx: list[int]) -> dict[str, torch.Tensor]:
        return collate_compact_graphs([valid_graphs[k] for k in b_idx])

    loader = PinnedPrefetchLoader(batches, _collate, w13_scorer.device, prefetch=getattr(w13_scorer, "prefetch", 2), pin_memory=True)
    with torch.inference_mode(), amp_context(
        w13_scorer.device, use_amp=(getattr(w13_scorer, "amp_dtype", None) is not None), bit_exact=getattr(w13_scorer, "bit_exact", None)
    ):
        for bi, gb in loader:
            b_idx = batches[bi]
            m_enc = w13_scorer.model.encode_molecules(gb)
            atom_toks = m_enc["atom_tokens"].detach().to(dtype=torch.float16).cpu().numpy()
            atom_mask = m_enc["atom_mask"].detach().cpu().numpy()
            g_vecs = m_enc["global_vec"].detach().to(dtype=torch.float16).cpu().numpy()
            for j, orig_k in enumerate(b_idx):
                n_atoms = int(atom_mask[j].sum())
                w13_scorer._smi_cache[valid_smis[orig_k]] = (
                    np.ascontiguousarray(atom_toks[j, :n_atoms]),
                    np.ascontiguousarray(g_vecs[j]),
                    valid_fps[orig_k],
                )


def _batch_competition_keys_inproc(
    smiles: Sequence[str],
    *,
    n_threads: int = 8,
    mp_pool: PreCudaSpawnPool | None = None,
) -> list[str | None]:
    """Compute exact competition_key using native C++20/OpenMP, pre-CUDA `spawn` pool fallback, or in-process RDKit."""
    if not smiles:
        return []
    if fast_chem.is_available():
        return fast_chem.batch_competition_keys(list(smiles), n_threads=max(1, min(int(n_threads), C.MAX_CPU_WORKERS)))
    if mp_pool is not None:
        return mp_pool.batch_competition_keys(smiles)
    return _worker_compkey_chunk(list(smiles))


def _tier1_union_order(ens4_vals: np.ndarray, h1_vals: np.ndarray, *, ens4_frac: float = 0.75) -> np.ndarray:
    """Interleave `ens4` and `W13-C1 h1_bce` in 3:1 ratio (75%/25%) for lazy competition_key filtering."""
    n = len(ens4_vals)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    e = np.asarray(ens4_vals, dtype=np.float64)
    h = np.asarray(h1_vals, dtype=np.float64)
    e_ord = np.argsort(-np.where(np.isfinite(e), e, -1e18), kind="mergesort")
    h_ord = np.argsort(-np.where(np.isfinite(h), h, -1e18), kind="mergesort")
    seen = np.zeros(n, dtype=bool)
    out = np.empty(n, dtype=np.int64)
    k = 0
    ie = 0
    ih = 0
    e_step = max(1, int(round(4.0 * float(ens4_frac))))
    h_step = max(1, 4 - e_step)
    while k < n:
        added = 0
        while added < e_step and ie < n:
            idx = int(e_ord[ie])
            ie += 1
            if not seen[idx]:
                seen[idx] = True
                out[k] = idx
                k += 1
                added += 1
        added = 0
        while added < h_step and ih < n:
            idx = int(h_ord[ih])
            ih += 1
            if not seen[idx]:
                seen[idx] = True
                out[k] = idx
                k += 1
                added += 1
        if ie >= n and ih >= n:
            break
    return out[:k]


def select_finalists_lazy_ck(
    smiles: Sequence[str],
    rank_order: np.ndarray,
    keep_k: int,
    *,
    seen_keys: set[str],
    excluded_keys: set[str],
    protected_keys: set[str],
    batch_size: int = 128,
    n_threads: int = 8,
    mp_pool: PreCudaSpawnPool | None = None,
) -> tuple[list[int], list[str], int]:
    """Lazily compute exact `competition_key` in batches ONLY on top Tier-1 finalists (ZERO fork)."""
    accepted_idx: list[int] = []
    accepted_keys: list[str] = []
    local_seen: set[str] = set()
    n_checked = 0
    n_ord = len(rank_order)
    bs = max(1, int(batch_size))
    pos = 0
    while pos < n_ord and len(accepted_idx) < keep_k:
        take = min(n_ord - pos, max(bs, (keep_k - len(accepted_idx)) * 2))
        batch_indices = [int(rank_order[j]) for j in range(pos, pos + take)]
        pos += take
        batch_smis = [smiles[i] for i in batch_indices]
        cks = _batch_competition_keys_inproc(batch_smis, n_threads=n_threads, mp_pool=mp_pool)
        n_checked += len(batch_indices)
        for idx_i, ck in zip(batch_indices, cks):
            if not ck:
                continue
            if ck in seen_keys or ck in excluded_keys or ck in protected_keys or ck in local_seen:
                continue
            local_seen.add(ck)
            accepted_idx.append(idx_i)
            accepted_keys.append(ck)
            if len(accepted_idx) >= keep_k:
                break
    return accepted_idx, accepted_keys, n_checked


class V2Tier1Engine:
    """Accelerated Tier-1 engine using C++20/OpenMP mutator + budgeted crossover + `Tier1FastScorer`."""

    def __init__(
        self,
        inputs_dir: Path,
        w13_scorer: Any,
        *,
        device: str = "cpu",
        threads: int = 8,
        cuda_precision: str | None = None,
        mp_pool: PreCudaSpawnPool | None = None,
    ) -> None:
        self.inputs_dir = Path(inputs_dir)
        self.device = str(device)
        self.threads = max(1, min(int(threads), C.MAX_CPU_WORKERS))
        self.w13_scorer = w13_scorer
        self.mp_pool = mp_pool
        self.ranker_paths = tuple(self.inputs_dir / rel for _, rel in C.ENS4_CKPTS)
        prec = cuda_precision or _pick_cuda_precision(self.device)
        self.tier1_scorer = Tier1FastScorer(
            self.ranker_paths,
            device=self.device,
            bit_exact=False,
            cuda_precision=prec,
            n_threads=self.threads,
            torch_threads=self.threads if self.device == "cpu" else None,
        )
        # query_key -> dict(q_mats: list[np.ndarray | None] of (n_spec, d_model), weights: np.ndarray | None of (n_spec,))
        # Preserves per-spectrum embeddings WITHOUT L2-renormalizing the pooled mean, matching production `contrastive.Ranker`!
        self._q_ens4: dict[str, dict[str, Any]] = {}
        # query_key -> (5286,) float64 query H1 FP logits (or None)
        self._q_h1_logits: dict[str, np.ndarray | None] = {}

    def precompute_ens4_queries(self, ds: str, spectra3_path: Path, mids: list[str]) -> None:
        """Embed query spectra once per checkpoint (preserving per-spectrum vectors & adduct weights), then release encoders."""
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank.stage import read_spectra

        if not mids:
            return
        spec = read_spectra(spectra3_path, mids, ranker_columns=True)
        has_peaks = np.diff(spec["off"]) > 0
        smol = np.asarray(spec["mol"], dtype=np.int64)
        w_all = CON.adduct_weights(spec["adduct"], None)
        q_in = CON.query_inputs(spec)

        per_ckpt_emb: list[np.ndarray] = []
        per_ckpt_fin: list[np.ndarray] = []
        for ckpt_path in self.ranker_paths:
            ranker = CON.Ranker(ckpt_path, device=self.device, threads=self.threads, log=lambda *_: None)
            try:
                q_emb = np.asarray(ranker.embed_spectra(*q_in), dtype=np.float32)
            finally:
                del ranker
            finite = np.isfinite(q_emb).all(axis=1) if len(q_emb) else np.zeros(0, bool)
            per_ckpt_emb.append(q_emb)
            per_ckpt_fin.append(finite)

        for local_m, mid in enumerate(mids):
            sp_idx = np.flatnonzero(smol == local_m)
            q_mats: list[np.ndarray | None] = []
            w_mats: list[np.ndarray | None] = []
            for r_idx in range(len(self.ranker_paths)):
                if not len(sp_idx):
                    q_mats.append(None)
                    w_mats.append(None)
                    continue
                use = CON.used_spectra(has_peaks[sp_idx], per_ckpt_fin[r_idx][sp_idx])
                if not len(use):
                    q_mats.append(None)
                    w_mats.append(None)
                    continue
                sp_used = sp_idx[use]
                q_mats.append(np.ascontiguousarray(per_ckpt_emb[r_idx][sp_used], dtype=np.float32))
                w_mats.append(np.ascontiguousarray(w_all[sp_used], dtype=np.float32))
            self._q_ens4[f"{ds}:{mid}"] = {"q_mats": q_mats, "w_mats": w_mats}

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_h1_logits(self, qkey: str, specs16: list[dict[str, Any]], formula: str) -> np.ndarray | None:
        cache_key = f"{qkey}|{formula}"
        if cache_key in self._q_h1_logits:
            return self._q_h1_logits[cache_key]
        if not specs16:
            self._q_h1_logits[cache_key] = None
            return None
        enc_map = self.w13_scorer._encode_spec_pairs(
            {0: specs16},
            [(0, str(formula))],
            infer_missing_adduct=True,
        )
        enc = enc_map.get((0, str(formula)))
        if enc is None or "mean_fp_logits" not in enc:
            self._q_h1_logits[cache_key] = None
            return None
        mean_logits = np.asarray(enc["mean_fp_logits"], dtype=np.float64)
        if not np.all(np.isfinite(mean_logits)):
            self._q_h1_logits[cache_key] = None
            return None
        self._q_h1_logits[cache_key] = mean_logits
        return mean_logits

    def score_smiles_batch(
        self,
        qkey: str,
        specs16: list[dict[str, Any]],
        smiles: Sequence[str],
        formulas: Sequence[str],
        *,
        return_per_ranker: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Single-parse fused `ens4` (`zscore_mean`) + `W13-C1 h1_bce` scoring via `Tier1FastScorer`.

        Uses exact per-spectrum adduct-weighted cosine pooling (matching production `contrastive.Ranker`).
        """
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank import scorers

        n = len(smiles)
        n_rk = len(self.ranker_paths)
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            if return_per_ranker:
                return empty, empty.copy(), [empty.copy() for _ in range(n_rk)]
            return empty, empty.copy()

        q_ent = self._q_ens4.get(qkey)
        if not (fast_chem.native_available() and fast_chem.has_tier1_native()) and self.mp_pool is not None:
            feat = self.mp_pool.featurize_tier1(smiles)
        else:
            feat = self.tier1_scorer.featurize_smiles(smiles, include_compkey=False)
        lens, idx, cnt = feat["ens4"]
        fp_packed, fp_ok = feat["fp5286"]

        # 1. Exact per-spectrum adduct-weighted cosine per checkpoint (ZERO query-vector renormalization drift!)
        parts: list[np.ndarray] = [np.full(n, np.nan, dtype=np.float64) for _ in range(n_rk)]
        if q_ent is not None and any(qm is not None for qm in q_ent["q_mats"]):
            q_mats = q_ent["q_mats"]
            w_mats = q_ent["w_mats"]
            # Fast path when all 4 checkpoints share the exact same spectrum count & weights
            same_w = all(
                qm is not None and w_mats[k] is not None and w_mats[0] is not None and np.array_equal(w_mats[k], w_mats[0])
                for k, qm in enumerate(q_mats)
            )
            if same_w and w_mats[0] is not None:
                _, raw_parts = self.tier1_scorer.score_ens4_from_sparse(
                    lens,
                    idx,
                    cnt,
                    [qm for qm in q_mats if qm is not None],
                    adduct_weights=w_mats[0],
                    pooling="weighted-mean",
                    return_per_ranker=True,
                )
                parts = [np.asarray(p, dtype=np.float64) for p in raw_parts]
            else:
                embs = self.tier1_scorer.embed_ens4_from_sparse(lens, idx, cnt)
                invalid = lens < 0
                for k in range(n_rk):
                    qm = q_mats[k]
                    wm = w_mats[k]
                    if qm is None or wm is None:
                        continue
                    sims_k = (qm @ embs[k].T).astype(np.float64)
                    if np.any(invalid):
                        sims_k[:, invalid] = np.nan
                    parts[k] = np.asarray(CON.weighted_mean(sims_k, wm, capped=False), dtype=np.float64)

            ens4_scores = np.asarray(
                scorers.combine_checkpoint_cosines(parts, np.zeros(n, dtype=np.int64), mode="zscore_mean"),
                dtype=np.float64,
            )
        else:
            ens4_scores = np.full(n, np.nan, dtype=np.float64)

        # 2. W13-C1 h1_bce grouped by formula (reuses packed fp5286 from the same single parse!)
        h1_scores = np.full(n, np.nan, dtype=np.float64)
        if specs16:
            by_form: dict[str, list[int]] = {}
            for i, f in enumerate(formulas):
                by_form.setdefault(str(f), []).append(i)
            for f, idxs in by_form.items():
                q_logits = self._get_h1_logits(qkey, specs16, f)
                if q_logits is None:
                    continue
                arr_i = np.asarray(idxs, dtype=np.int64)
                h1_scores[arr_i] = self.tier1_scorer.score_h1_from_packed(fp_packed[arr_i], fp_ok[arr_i], q_logits)

        if return_per_ranker:
            return ens4_scores, h1_scores, parts
        return ens4_scores, h1_scores

    def generate_and_select_round(
        self,
        qkey: str,
        specs16: list[dict[str, Any]],
        parents: Sequence[Mapping[str, Any]],
        *,
        seen_smiles: set[str],
        seen_keys: set[str],
        excluded_keys: set[str],
        protected_keys: set[str],
        round_budget: int = 350,
        max_products_per_parent: int = 300,
        crossover_parents: int = 28,
        max_crossover_products: int = 300,
        crossover_budget_s: float = 0.30,
        ens4_frac: float = 0.75,
    ) -> dict[str, Any]:
        """Generate unary (C++20/OpenMP) + crossover (budgeted in-proc) neighbors, score Tier-1, select finalists."""
        t_mut0 = time.perf_counter()
        parent_smis = [str(p["smiles"]) for p in parents]
        if not (fast_chem.native_available() and fast_chem.has_tier1_native()) and self.mp_pool is not None:
            mut_res = self.mp_pool.mutate_seeds(
                parent_smis,
                moves=ALL_UNARY_MOVES,
                max_products_per_seed=int(max_products_per_parent),
                dedup_across_seeds=True,
                sort_output=True,
            )
        else:
            mut_res = mutate_seeds(
                parent_smis,
                moves=ALL_UNARY_MOVES,
                max_products_per_seed=int(max_products_per_parent),
                dedup_across_seeds=True,
                sort_output=True,
                n_threads=self.threads,
            )
        t_mut = time.perf_counter() - t_mut0

        uniq_new_by_smi: dict[str, tuple[str, str, str, int, str]] = {}
        n_raw_unary = len(mut_res["smiles"])
        for smi, s_idx, mv_name in zip(mut_res["smiles"], mut_res["seed_idx"], mut_res["moves"]):
            if smi in seen_smiles or smi in uniq_new_by_smi:
                continue
            p = parents[int(s_idx)]
            uniq_new_by_smi[smi] = (smi, str(mv_name), str(p["formula"]), int(p["formula_key"]), str(p["key"]))

        # Budgeted in-process exact-formula genetic crossover across top parents grouped by formula
        t_xo0 = time.perf_counter()
        n_raw_xover = 0
        xover_deadline = t_xo0 + max(0.05, float(crossover_budget_s))
        by_form: dict[tuple[str, int], list[str]] = {}
        for p in parents[: max(2, int(crossover_parents))]:
            by_form.setdefault((str(p["formula"]), int(p["formula_key"])), []).append(str(p["smiles"]))
        for (form, fk), smi_list in by_form.items():
            if len(smi_list) < 2 or time.perf_counter() > xover_deadline:
                continue
            prods = OP.crossover_exact_formula(smi_list, form, max_products=int(max_crossover_products))
            n_raw_xover += len(prods)
            for child_smi, op_name in prods:
                if child_smi not in seen_smiles and child_smi not in uniq_new_by_smi:
                    uniq_new_by_smi[child_smi] = (child_smi, str(op_name), form, fk, "crossover")
        t_xo = time.perf_counter() - t_xo0

        if not uniq_new_by_smi:
            empty = np.zeros(0, dtype=np.float64)
            return {
                "selected": [],
                "ens4": empty,
                "ens4_parts": [empty.copy() for _ in range(len(self.ranker_paths))],
                "h1_bce": empty.copy(),
                "stats": {
                    "n_raw_unary": n_raw_unary,
                    "n_raw_xover": n_raw_xover,
                    "n_uniq_new": 0,
                    "n_ck_checked": 0,
                    "n_selected": 0,
                    "tier1_mutate_s": t_mut,
                    "tier1_xover_s": t_xo,
                    "tier1_score_s": 0.0,
                    "tier1_ck_s": 0.0,
                },
            }

        new_items = list(uniq_new_by_smi.values())
        new_smis = [it[0] for it in new_items]
        new_forms = [it[2] for it in new_items]

        t_sc0 = time.perf_counter()
        e_vals, h1_vals, e_parts = self.score_smiles_batch(qkey, specs16, new_smis, new_forms, return_per_ranker=True)
        t_sc = time.perf_counter() - t_sc0

        t_ck0 = time.perf_counter()
        rank_order = _tier1_union_order(e_vals, h1_vals, ens4_frac=ens4_frac)
        acc_idx, acc_keys, n_ck_checked = select_finalists_lazy_ck(
            new_smis,
            rank_order,
            int(round_budget),
            seen_keys=seen_keys,
            excluded_keys=excluded_keys,
            protected_keys=protected_keys,
            batch_size=128,
            n_threads=self.threads,
            mp_pool=self.mp_pool,
        )
        t_ck = time.perf_counter() - t_ck0

        selected = [
            (new_items[i][0], ck, new_items[i][2], new_items[i][3], new_items[i][1], new_items[i][4])
            for i, ck in zip(acc_idx, acc_keys)
        ]
        idx_arr = np.asarray(acc_idx, dtype=np.int64)
        return {
            "selected": selected,
            "ens4": e_vals[idx_arr] if len(idx_arr) else np.zeros(0, dtype=np.float64),
            "ens4_parts": [p[idx_arr] if len(idx_arr) else np.zeros(0, dtype=np.float64) for p in e_parts],
            "h1_bce": h1_vals[idx_arr] if len(idx_arr) else np.zeros(0, dtype=np.float64),
            "stats": {
                "n_raw_unary": n_raw_unary,
                "n_raw_xover": n_raw_xover,
                "n_uniq_new": len(new_items),
                "n_ck_checked": int(n_ck_checked),
                "n_selected": len(selected),
                "tier1_mutate_s": t_mut,
                "tier1_xover_s": t_xo,
                "tier1_score_s": t_sc,
                "tier1_ck_s": t_ck,
            },
        }


class PersistentFlareScorer:
    """Loads one `FlareMaxSimModel` (`flare_v2_ema.pt` or `flare_v1_last.pt`) ONCE, pre-encodes all query
    spectra ONCE, and scores arbitrary candidate SMILES per query with flat RSS (`clear_per_query_cache`)."""

    def __init__(
        self,
        ckpt_path: Path,
        *,
        adduct_weights_table: str | None = "formate_equal",
        device: str = "cpu",
        threads: int = 8,
        mol_batch_size: int = 256,
        use_amp: bool | None = None,
        mp_pool: PreCudaSpawnPool | None = None,
    ) -> None:
        from pipeline.flare.model import FlareMaxSimModel

        self.ckpt_path = Path(ckpt_path)
        self.adduct_weights_table = adduct_weights_table
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.threads = max(1, min(int(threads), C.MAX_CPU_WORKERS))
        self.mol_batch_size = max(1, int(mol_batch_size))
        self.use_amp = self.is_cuda if use_amp is None else bool(use_amp)
        self.mp_pool = mp_pool

        self.model, self.rec = FlareMaxSimModel.load(self.ckpt_path, device=str(self.device))
        self.model.configure_fast_path(
            sparse_front_end=True,
            ff_fourier_bf16=False,
            use_sdpa=True,
            compile_dreams=False,
            compile_graphormer=False,
        )
        self.model.eval()
        self.strip_stereo = bool(self.model.strip_stereo)
        self.itf = str(self.rec.get("intensity_transform", "linear"))
        self.is_mol_cond = bool(self.model.is_molecule_conditioned)

        # query_key -> dict(pt, pm, pw, pg, w) on CPU
        self._q_specs: dict[str, dict[str, Any] | None] = {}
        # smi -> (atom_tokens_fp16_cpu, global_vec_fp32_cpu) or None (cleared per query!)
        self._mol_cache: dict[str, tuple[torch.Tensor, torch.Tensor] | None] = {}

    def clear_per_query_cache(self) -> None:
        self._mol_cache.clear()

    def close(self) -> None:
        self._mol_cache.clear()
        self._q_specs.clear()
        del self.model
        if self.is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def precompute_query_spectra(self, ds: str, spectra3_path: Path, mids: list[str]) -> None:
        from pipeline.amp_utils import amp_context
        from pipeline.flare import scorer as FS
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank.stage import read_spectra

        if not mids:
            return
        spec = read_spectra(spectra3_path, mids, ranker_columns=True)
        smol = np.asarray(spec["mol"], dtype=np.int64)
        all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = CON.query_inputs(spec)
        n_spec = len(all_mzs)
        if n_spec == 0:
            for mid in mids:
                self._q_specs[f"{ds}:{mid}"] = None
            return

        has_peaks = np.array([len(m) > 0 for m in all_mzs], dtype=bool)
        w_all = CON.adduct_weights(all_adducts, self.adduct_weights_table)

        parts: list[dict[str, torch.Tensor]] = []
        bs = 64
        with amp_context(self.device, use_amp=False):
            for i in range(0, n_spec, bs):
                sl = slice(i, i + bs)
                qb = FS.query_batch(
                    all_mzs[sl],
                    all_its[sl],
                    all_precs[sl],
                    all_adducts[sl],
                    all_insts[sl],
                    all_energies[sl],
                    intensity_transform=self.itf,
                )
                qb_dev = FS._move_spec_batch(qb, self.device)
                so = self.model.encode_spectra(qb_dev)
                parts.append({k: v.detach().cpu() for k, v in so.items()})

        d_int = int(self.model.spec_encoder.d_int)
        max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
        pt = torch.zeros((n_spec, max_p, d_int), dtype=torch.float32)
        pm = torch.zeros((n_spec, max_p), dtype=torch.bool)
        pw = torch.zeros((n_spec, max_p), dtype=torch.float32)
        pg = torch.zeros((n_spec, d_int), dtype=torch.float32)
        cur = 0
        for p in parts:
            b, np_c, _ = p["peak_tokens"].shape
            pt[cur : cur + b, :np_c] = p["peak_tokens"]
            pm[cur : cur + b, :np_c] = p["peak_mask"]
            pw[cur : cur + b, :np_c] = p["peak_weights"]
            pg[cur : cur + b] = p["global_vec"]
            cur += b

        finite = (
            torch.isfinite(pg).all(dim=1)
            & torch.isfinite(pt).all(dim=(1, 2))
            & torch.isfinite(pw).all(dim=1)
        ).numpy()

        for local_m, mid in enumerate(mids):
            sp_idx = np.flatnonzero(smol == local_m)
            if not len(sp_idx):
                self._q_specs[f"{ds}:{mid}"] = None
                continue
            use = CON.used_spectra(has_peaks[sp_idx], finite[sp_idx])
            if not len(use):
                self._q_specs[f"{ds}:{mid}"] = None
                continue
            sp_u = sp_idx[use]
            self._q_specs[f"{ds}:{mid}"] = {
                "pt": pt[sp_u],
                "pm": pm[sp_u],
                "pw": pw[sp_u],
                "pg": pg[sp_u],
                "w": np.asarray(w_all[sp_u], dtype=np.float64),
            }

    @torch.no_grad()
    def _ensure_smiles(self, smiles: Sequence[str]) -> None:
        from pipeline.amp_utils import amp_context
        from pipeline.flare import scorer as FS

        missing = [s for s in dict.fromkeys(smiles) if s not in self._mol_cache]
        if not missing:
            return
        # Featurize via C++ fast_chem when available, else pre-CUDA spawn pool, else in-process RDKit (ZERO fork!)
        if not fast_chem.is_available() and self.mp_pool is not None:
            graphs = self.mp_pool.featurize_flare_graphs(missing, strip_stereo=self.strip_stereo)
        else:
            graphs = FS.featurize_unique_smiles(missing, processes=1, **({"strip_stereo": True} if self.strip_stereo else {}))
        valid_idx = [i for i, g in enumerate(graphs) if g is not None]
        for i, s in enumerate(missing):
            if graphs[i] is None:
                self._mol_cache[s] = None
        if not valid_idx:
            return
        # Length-sort by num_atoms to minimize padding FLOPs
        valid_sorted = sorted(valid_idx, key=lambda i: int(graphs[i]["num_atoms"]))
        with amp_context(self.device, use_amp=self.use_amp):
            for s0 in range(0, len(valid_sorted), self.mol_batch_size):
                b_loc = valid_sorted[s0 : s0 + self.mol_batch_size]
                gb_cpu = FS.collate_compact_graphs([graphs[i] for i in b_loc])
                FS.validate_compact_graph_batch(gb_cpu)
                gb_dev = FS.move_graph_batch(gb_cpu, self.device)
                mo = self.model.encode_molecules(gb_dev)
                at_cpu = mo["atom_tokens"].detach().to(torch.float16).cpu()
                gv_cpu = mo["global_vec"].detach().float().cpu()
                for j, loc_i in enumerate(b_loc):
                    na = int(graphs[loc_i]["num_atoms"])
                    self._mol_cache[missing[loc_i]] = (at_cpu[j, :na], gv_cpu[j])

    @torch.no_grad()
    def score_query(self, query_key: str, smiles: Sequence[str]) -> np.ndarray:
        """Score candidate SMILES against one query using exact FLARE `combined` MaxSim + weighted-mean pooling."""
        from pipeline.isomer_rank import contrastive as CON

        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        qsp = self._q_specs.get(query_key)
        if qsp is None:
            return np.full(n, np.nan, dtype=np.float64)

        self._ensure_smiles(smiles)
        ok_pos = [i for i, s in enumerate(smiles) if self._mol_cache.get(s) is not None]
        out = np.full(n, np.nan, dtype=np.float64)
        if not ok_pos:
            return out

        pt_d = qsp["pt"].to(self.device)
        pm_d = qsp["pm"].to(self.device)
        pw_d = qsp["pw"].to(self.device)
        pg_d = qsp["pg"].to(self.device)
        w_q = qsp["w"]
        n_sp = int(pt_d.shape[0])

        # Score in batches on device
        sims_all = np.full((n_sp, len(ok_pos)), np.nan, dtype=np.float64)
        bs = self.mol_batch_size
        for s0 in range(0, len(ok_pos), bs):
            s1 = min(s0 + bs, len(ok_pos))
            sub_smis = [smiles[ok_pos[j]] for j in range(s0, s1)]
            m_b = len(sub_smis)
            entries = [self._mol_cache[s] for s in sub_smis]
            max_a = max(int(e[0].shape[0]) for e in entries if e is not None)
            d_int = int(entries[0][0].shape[1])  # type: ignore[index]
            at = torch.zeros((m_b, max_a, d_int), dtype=torch.float32)
            am = torch.zeros((m_b, max_a), dtype=torch.bool)
            gv = torch.zeros((m_b, d_int), dtype=torch.float32)
            for j, ent in enumerate(entries):
                assert ent is not None
                na = int(ent[0].shape[0])
                at[j, :na] = ent[0].float()
                am[j, :na] = True
                gv[j] = ent[1]
            at_d = at.to(self.device)
            am_d = am.to(self.device)
            gv_d = gv.to(self.device)
            # Vectorized S-to-K scoring across all spectra of this query in one call -> (n_sp, m_b)
            res = self.model.scorer.score_all_pairs(
                pt_d,
                pm_d,
                pw_d,
                pg_d,
                at_d,
                am_d,
                gv_d,
            )
            sims_all[:, s0:s1] = res["score"].detach().float().cpu().numpy().astype(np.float64)

        pooled = CON.weighted_mean(sims_all, w_q, capped=False)
        out[np.asarray(ok_pos, dtype=np.int64)] = pooled
        return out


def select_diverse_parents(
    pool_records: Sequence[Mapping[str, Any]],
    guide_scores: np.ndarray,
    *,
    n_total: int = 32,
    n_top: int = 24,
    diversity_tanimoto: float = 0.75,
) -> list[int]:
    """Select `n_total` parent indices: top `n_top` by `guide_scores` + up to `n_total - n_top` diverse
    parents with Morgan r2 2048 Tanimoto `< diversity_tanimoto` to all already-selected parents."""
    n = len(pool_records)
    if n == 0 or n_total <= 0:
        return []
    k_tot = min(int(n_total), n)
    k_top = min(max(1, int(n_top)), k_tot)
    sc = np.asarray(guide_scores, dtype=np.float64)
    order = np.argsort(-np.where(np.isfinite(sc), sc, -1e18), kind="mergesort")

    chosen: list[int] = [int(i) for i in order[:k_top]]
    if len(chosen) >= k_tot:
        return chosen

    chosen_fps: list[np.ndarray] = []
    for idx in chosen:
        fp = C.packed_morgan2048(str(pool_records[idx]["smiles"]))
        if fp is not None:
            chosen_fps.append(fp)

    chosen_set = set(chosen)
    fallback: list[int] = []
    for raw_idx in order[k_top:]:
        idx = int(raw_idx)
        if len(chosen) >= k_tot:
            break
        fp = C.packed_morgan2048(str(pool_records[idx]["smiles"]))
        if fp is None:
            fallback.append(idx)
            continue
        if chosen_fps:
            mat = np.stack(chosen_fps, axis=0)
            max_t = float(np.max(C.tanimoto_packed(mat, fp)))
            if max_t >= float(diversity_tanimoto):
                fallback.append(idx)
                continue
        chosen.append(idx)
        chosen_set.add(idx)
        chosen_fps.append(fp)

    for idx in fallback:
        if len(chosen) >= k_tot:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
    return chosen


def compute_guide_score(
    ens4: np.ndarray,
    glacier_v2: np.ndarray,
    flare_v2: np.ndarray,
    w13_h2: np.ndarray,
    w13_h1_bce: np.ndarray,
    *,
    guide_mode: str = "fast_3verif",
    combiner_v2_cfg: Mapping[str, Any] | None = None,
    w13_guide_weight: float = 0.015,
    h1_frac: float = 0.25,
    custom_weights: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Compute per-query Tier-2 search guide score for parent selection.

    Modes:
      - `fast_3verif` (default, 0 fitted weights): frozen `0.494` `combiner_v2` on
        `{"ranker": ens4, "glacier": glacier_v2, "flare_v2": flare_v2}` + variance-locked `W13-C1`
        (`h1_frac=0.25`, `weight=w13_guide_weight`).
      - `glacier_h2`: `0.75 * z(glacier_v2) + 0.25 * z(w13c1_h2)` (W1-A v1 ablation).
      - `custom`: non-negative weighted sum of per-query z-scores over
        `ens4`, `glacier_v2`, `flare_v2`, `w13c1_h2`, `w13c1_h1_bce`.
    """
    n = len(glacier_v2)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    if guide_mode == "glacier_h2":
        z_gl = C.zscore_1d(glacier_v2)
        z_h2 = C.zscore_1d(w13_h2)
        has_gl = np.isfinite(glacier_v2)
        has_h2 = np.isfinite(w13_h2)
        return np.where(has_gl & has_h2, 0.75 * z_gl + 0.25 * z_h2, np.where(has_gl, z_gl, np.where(has_h2, z_h2, -999.0))).astype(np.float64)

    if guide_mode == "custom":
        if not custom_weights:
            raise ValueError("guide_mode='custom' requires non-empty custom_weights")
        ch_map = {
            "ens4": np.asarray(ens4, dtype=np.float64),
            "glacier_v2": np.asarray(glacier_v2, dtype=np.float64),
            "flare_v2": np.asarray(flare_v2, dtype=np.float64),
            "w13c1_h2": np.asarray(w13_h2, dtype=np.float64),
            "w13c1_h1_bce": np.asarray(w13_h1_bce, dtype=np.float64),
        }
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)
        for name, w_raw in custom_weights.items():
            w = float(w_raw)
            if w < 0.0 or not math.isfinite(w):
                raise ValueError(f"Custom guide weight for {name!r} must be finite and >= 0, got {w_raw!r}")
            if w == 0.0:
                continue
            if name not in ch_map:
                raise ValueError(f"Unknown custom guide channel {name!r}; expected one of {sorted(ch_map)}")
            arr = ch_map[name]
            fin = np.isfinite(arr)
            if np.any(fin):
                z = C.zscore_1d(arr)
                num += np.where(fin, w * z, 0.0)
                den += np.where(fin, w, 0.0)
        return np.where(den > 0.0, num / np.maximum(den, 1e-12), -999.0).astype(np.float64)

    if guide_mode != "fast_3verif":
        raise ValueError(f"Unsupported guide_mode: {guide_mode!r}")

    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.subformula_ranker.scorer import apply_variance_locked_blend

    cfg = combiner_v2_cfg if combiner_v2_cfg is not None else scv2.load_config(COMBINER_V2_PATH)[0]
    mol = np.zeros(n, dtype=np.int64)
    short = np.arange(n, dtype=np.int64)
    base = np.zeros(n, dtype=np.float64)
    ch_vals = {
        "ranker": np.asarray(ens4, dtype=np.float64),
        "glacier": np.asarray(glacier_v2, dtype=np.float64),
        "flare_v2": np.asarray(flare_v2, dtype=np.float64),
    }
    sp_cv2, _ = scv2.apply_combiner(cfg, mol, short, 1, ch_vals, base, ["pos_mh"])
    z_h2 = C.zscore_1d(w13_h2)
    z_h1 = C.zscore_1d(w13_h1_bce)
    sp_out, _ = apply_variance_locked_blend(
        sp_cv2, z_h2, z_h1, mol, 1, weight=float(w13_guide_weight), h1_frac=float(h1_frac)
    )
    return np.where(np.isfinite(sp_out), sp_out, -999.0).astype(np.float64)


def compute_0494_stack_scores(
    mol_codes: np.ndarray,
    n_molecules: int,
    *,
    ens4: np.ndarray,
    glacier_v2: np.ndarray,
    flare_v1: np.ndarray,
    flare_v2: np.ndarray,
    w13_h2: np.ndarray,
    w13_h1_bce: np.ndarray,
    anacross_pot: np.ndarray | None = None,
    anacross_covered: np.ndarray | None = None,
    combiner_v2_cfg: Mapping[str, Any] | None = None,
    w13_weight: float = 0.015,
    w13_h1_frac: float = 0.25,
    anacross_weight: float = 0.25,
    regimes: list[str] | None = None,
) -> dict[str, Any]:
    """Compute exact frozen `0.494` 4-verifier stack scores (`combiner_v2` + `W13-C1` + `F7-AnaCross`).

    Enforces `stdR == 1.0` (`0%` prior shrinkage) on both the W13-C1 blend and the F7-AnaCross blend.
    """
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.orth_anacross import prod_scorer as AP
    from pipeline.subformula_ranker.scorer import apply_variance_locked_blend

    mol = np.asarray(mol_codes, dtype=np.int64)
    n = int(len(mol))
    n_mol = int(n_molecules)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "sp_cv2": empty,
            "score_0492": empty,
            "score_0494": empty,
            "cv2_stats": {},
            "w13_stats": {"mean_std_ratio": 1.0, "max_abs_std_ratio_err": 0.0},
            "anacross_stats": {"mean_std_ratio": 1.0, "max_abs_std_ratio_err": 0.0},
        }

    cfg = combiner_v2_cfg if combiner_v2_cfg is not None else scv2.load_config(COMBINER_V2_PATH)[0]
    short = np.arange(n, dtype=np.int64)
    base = np.zeros(n, dtype=np.float64)
    regs = regimes if regimes is not None else ["pos_mh"] * n_mol
    ch_vals = {
        "ranker": np.asarray(ens4, dtype=np.float64),
        "glacier": np.asarray(glacier_v2, dtype=np.float64),
        "flare_v1": np.asarray(flare_v1, dtype=np.float64),
        "flare_v2": np.asarray(flare_v2, dtype=np.float64),
    }
    sp_cv2, cv2_stats = scv2.apply_combiner(cfg, mol, short, n_mol, ch_vals, base, regs)

    # Per-molecule z-scores for W13-C1 h2 and h1_bce
    z_h2 = np.zeros(n, dtype=np.float64)
    z_h1 = np.zeros(n, dtype=np.float64)
    h2_arr = np.asarray(w13_h2, dtype=np.float64)
    h1_arr = np.asarray(w13_h1_bce, dtype=np.float64)
    order = np.argsort(mol, kind="mergesort")
    m_sorted = mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a >= 2:
            idx = order[a:b]
            z_h2[idx] = C.zscore_1d(h2_arr[idx])
            z_h1[idx] = C.zscore_1d(h1_arr[idx])

    score_0492, w13_stats = apply_variance_locked_blend(
        sp_cv2, z_h2, z_h1, mol, n_mol, weight=float(w13_weight), h1_frac=float(w13_h1_frac)
    )

    if anacross_pot is not None and float(anacross_weight) > 0.0:
        pot_arr = np.asarray(anacross_pot, dtype=np.float64)
        cov_arr = (
            np.asarray(anacross_covered, dtype=bool)
            if anacross_covered is not None
            else np.isfinite(pot_arr) & (pot_arr != 0.0)
        )
        score_0494, ana_stats = AP.blend(
            score_0492,
            np.nan_to_num(pot_arr, nan=0.0),
            mol,
            float(anacross_weight),
            mode="raw",
            covered=cov_arr,
        )
    else:
        score_0494 = score_0492.copy()
        ana_stats = {
            "molecules": n_mol,
            "molecules_blended": 0,
            "molecules_kept": n_mol,
            "rows_covered": 0,
            "mean_std_ratio": 1.0,
            "max_abs_std_ratio_err": 0.0,
            "max_abs_mean_shift": 0.0,
            "rows_changed": 0,
        }

    return {
        "sp_cv2": sp_cv2,
        "score_0492": score_0492,
        "score_0494": score_0494,
        "cv2_stats": cv2_stats,
        "w13_stats": w13_stats,
        "anacross_stats": ana_stats,
    }


def clear_v2_per_query_caches(
    glacier_scorer: Any,
    flare_v2_scorer: PersistentFlareScorer | None,
    w13_scorer: Any,
) -> None:
    """Clear ALL per-query caches and collect garbage to guarantee flat host RSS (< 5 GB)."""
    if glacier_scorer is not None and hasattr(glacier_scorer, "clear_per_query_cache"):
        glacier_scorer.clear_per_query_cache()
    if flare_v2_scorer is not None:
        flare_v2_scorer.clear_per_query_cache()
    if w13_scorer is not None and hasattr(w13_scorer, "_smi_cache"):
        w13_scorer._smi_cache.clear()
    gc.collect()
