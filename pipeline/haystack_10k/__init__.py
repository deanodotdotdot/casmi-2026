"""Wave 16 Haystack Recognition Stress Test at K = 10,000 (`w16-haystack-10k`).

Extends the audited K = 1,000 Haystack Recognition Stress Test (`pipeline/haystack_recog/`) to
K = 10,000 realistic exact-formula decoys per query on the exact same 100 hard Class 3B queries:
  1. Fast Funnel (`ens4` + `W13-C1 v2 (h1_frac=0.25)` + `FLARE v2`, frozen weights, 0 fitted)
     across all ~1,000,000 rows.
  2. Full 0.494 4-verifier stack (`GLACIER v2 + FLARE v1/v2 + W13-C1 + 2-seed F7-AnaCross`,
     strict 4-way tautomer-safe T < 0.72 Class 3B relative exclusion) on:
       - Top-2,000 fast-funnel survivors (union Top-500 ens4) for all 100 queries, PLUS
       - ALL 10,000 unfiltered rows on a stratified 25-query calibration slice
         (15 Enveda + 5 T<0.45 + 5 0.45-0.72, seed=20261210).
"""
from __future__ import annotations

import builtins
import inspect
import json
import os
from pathlib import Path
from typing import Any

from pipeline.paths import INPUTS, OUT, ROOT

WORK = OUT / "w16_haystack_10k"
RESULTS = ROOT / "pipeline" / "results" / "w16_haystack_10k"

BASE_QUERIES_PATH = INPUTS / "w16_haystack_recog" / "queries_100.parquet"
BASE_POOL_PATH = INPUTS / "w16_haystack_recog" / "haystack_pool.parquet"

K_TARGET_DEFAULT = 10_000
K_GRID_10K: tuple[int, ...] = (50, 100, 200, 500, 1000, 2000, 5000, 10000)
FUNNEL_M_GRID: tuple[int, ...] = (200, 500, 1000, 2000)
FUNNEL_RECALL_KS: tuple[int, ...] = (100, 200, 500, 1000, 2000, 5000)

CALIB_SEED = 20261210
BUILD_SEED = 20261210
MAX_CPU_WORKERS = 6

# Frozen fast-funnel weights (0 fitted weights, all >= 0).
FAST_FUNNEL_WEIGHTS: dict[str, float] = {
    "ens4": 0.25,
    "flare_v2": 0.45,
    "w13c1_shipped": 0.30,
}
W13C1_H1_FRAC = 0.25

# Strictly forbidden label/provenance columns in uploaded manifest.parquet (Finding #2).
FORBIDDEN_LABEL_COLS: frozenset[str] = frozenset(
    {
        "is_truth",
        "is_answer",
        "answer",
        "truth",
        "answer_ckey",
        "truth_smiles",
        "truth_key",
        "is_adversarial_regio",
        "tanimoto_to_truth",
        "source",
        "tier",
        "decoy_rank_order",
    }
)

_LOCKED_PATH_TOKENS: tuple[str, ...] = (
    "sealed_1_3",
    "/casmi",
    "casmi2022",
    "casmi2017",
    "external_check",
    "final_slice_t1_outcome",
)
_FINAL_SLICE_TOKEN = "final_slice_t1.txt"


def _called_from_identity_load_protected() -> bool:
    """Return True only when the current call stack passes through `pipeline/evaluation/identity.py`."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            fn = frame.f_code.co_filename.replace("\\", "/")
            if fn.endswith("pipeline/evaluation/identity.py"):
                return True
            frame = frame.f_back
    finally:
        del frame
    return False


class ReadGuard:
    """Comprehensive self-contained read guard for `w16-haystack-10k` (ZERO imports from `pipeline.results.*`).

    Intercepts `builtins.open`, `Path.open`, `Path.read_bytes`, `Path.read_text`,
    `pq.read_table`, `pq.ParquetFile`, `pd.read_parquet`, and `np.load`.
    Refuses any CASMI / `sealed_1_3` / `external_check` / `final_slice_t1.txt` path
    (except `final_slice_t1.txt` via `pipeline.evaluation.identity.load_protected()`),
    enforces `molecule_id` allowlist predicates on `dev04_cube` tables when `dev_ids` is set,
    and writes a verifiable `w16_haystack_10k_read_guard/v2` JSON receipt on exit.
    """

    SCHEMA = "w16_haystack_10k_read_guard/v2"

    def __init__(self, receipt_path: Path) -> None:
        self.receipt_path = Path(receipt_path)
        self.dev_ids: set[str] = set()
        self.records: list[dict[str, Any]] = []
        self.denied: list[dict[str, str]] = []
        self._in_guard = False
        self._originals: dict[str, Any] = {}

    @staticmethod
    def _path_from_source(source: Any) -> Path | None:
        if isinstance(source, (str, os.PathLike)):
            return Path(os.path.abspath(os.fspath(source)))
        return None

    def _check_locked(self, p: Path, *, kind: str) -> None:
        low = str(p).lower()
        if any(tok in low for tok in _LOCKED_PATH_TOKENS):
            self.denied.append({"path": str(p), "kind": kind, "reason": "locked path"})
            raise PermissionError(f"w16_haystack_10k ReadGuard: refused locked path {p}")
        if _FINAL_SLICE_TOKEN in low and not _called_from_identity_load_protected():
            self.denied.append({"path": str(p), "kind": kind, "reason": "direct read of final_slice_t1.txt"})
            raise PermissionError(f"w16_haystack_10k ReadGuard: refused direct read of {p}")

    def _validate(self, source: Any, filters: Any = None, *, kind: str = "parquet") -> Path | None:
        p = self._path_from_source(source)
        if p is None:
            return None
        self._check_locked(p, kind=kind)
        if ("dev04_cube" in p.parts or "evaluation_runs" in p.parts) and self.dev_ids and kind in ("pq.read_table", "pd.read_parquet", "parquet"):
            if not filters:
                self.denied.append({"path": str(p), "kind": kind, "reason": "missing molecule_id predicate on dev table"})
                raise PermissionError(f"w16_haystack_10k ReadGuard: missing predicate on {p}")
            # Normalize PyArrow DNF filters into a list of OR clauses (each clause is a list of AND tuples).
            # Every OR clause MUST contain a positive `molecule_id` predicate strictly within `self.dev_ids`.
            clauses = [list(filters)] if isinstance(filters[0], tuple) else [list(c) for c in filters]
            if not clauses:
                self.denied.append({"path": str(p), "kind": kind, "reason": "empty DNF clauses on dev table"})
                raise PermissionError(f"w16_haystack_10k ReadGuard: empty filter clauses on {p}")
            for cl in clauses:
                has_mol_pred = False
                for item in cl:
                    if not isinstance(item, tuple) or len(item) != 3:
                        continue
                    col, op, val = item
                    if col == "molecule_id" and op in ("in", "==", "="):
                        has_mol_pred = True
                        vals = list(val) if op == "in" else [val]
                        if not vals:
                            self.denied.append({"path": str(p), "kind": kind, "reason": "empty molecule_id predicate"})
                            raise PermissionError(f"w16_haystack_10k ReadGuard: empty molecule_id predicate on {p}")
                        outside = [str(v) for v in vals if str(v) not in self.dev_ids]
                        if outside:
                            self.denied.append({"path": str(p), "kind": kind, "reason": "molecule_id outside dev_ids"})
                            raise PermissionError(f"w16_haystack_10k ReadGuard: molecule_id outside allowlist on {p}")
                if not has_mol_pred:
                    self.denied.append({"path": str(p), "kind": kind, "reason": "OR clause missing molecule_id predicate"})
                    raise PermissionError(f"w16_haystack_10k ReadGuard: OR clause missing molecule_id predicate on {p}")
        return p

    def _record(self, p: Path | None, *, kind: str, filtered: bool = False) -> None:
        if p is None:
            return
        # Record data/project reads (skip Python stdlib/venv internals to keep receipt compact & readable)
        s = str(p)
        if "/.venv/" in s or "/site-packages/" in s or s.startswith("/usr/") or s.startswith("/proc/"):
            return
        self.records.append({"path": s, "kind": kind, "filtered": bool(filtered)})

    def __enter__(self) -> "ReadGuard":
        import numpy as np
        import pandas as pd
        import pyarrow.parquet as pq

        orig_open = builtins.open
        orig_path_open = Path.open
        orig_read_bytes = Path.read_bytes
        orig_read_text = Path.read_text
        orig_pq_read_table = pq.read_table
        orig_pq_file = pq.ParquetFile
        orig_pd_read_parquet = pd.read_parquet
        orig_np_load = np.load

        self._originals = {
            "open": orig_open,
            "Path.open": orig_path_open,
            "Path.read_bytes": orig_read_bytes,
            "Path.read_text": orig_read_text,
            "pq.read_table": orig_pq_read_table,
            "pq.ParquetFile": orig_pq_file,
            "pd.read_parquet": orig_pd_read_parquet,
            "np.load": orig_np_load,
        }

        guard = self

        def _guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard and isinstance(file, (str, os.PathLike)):
                guard._in_guard = True
                try:
                    p = guard._validate(file, kind="open")
                    if "r" in str(mode) or "+" in str(mode):
                        guard._record(p, kind="open")
                finally:
                    guard._in_guard = False
            return orig_open(file, mode, *args, **kwargs)

        def _guarded_path_open(self_p: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(self_p, kind="Path.open")
                    if "r" in str(mode) or "+" in str(mode):
                        guard._record(p, kind="Path.open")
                finally:
                    guard._in_guard = False
            return orig_path_open(self_p, mode, *args, **kwargs)

        def _guarded_read_bytes(self_p: Path) -> bytes:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(self_p, kind="Path.read_bytes")
                    guard._record(p, kind="Path.read_bytes")
                finally:
                    guard._in_guard = False
            return orig_read_bytes(self_p)

        def _guarded_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(self_p, kind="Path.read_text")
                    guard._record(p, kind="Path.read_text")
                finally:
                    guard._in_guard = False
            return orig_read_text(self_p, *args, **kwargs)

        def _guarded_pq_read_table(source: Any, *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(source, kwargs.get("filters"), kind="pq.read_table")
                    guard._record(p, kind="pq.read_table", filtered=bool(kwargs.get("filters")))
                finally:
                    guard._in_guard = False
            return orig_pq_read_table(source, *args, **kwargs)

        def _guarded_pq_file(source: Any, *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(source, kind="pq.ParquetFile")
                    guard._record(p, kind="pq.ParquetFile")
                finally:
                    guard._in_guard = False
            return orig_pq_file(source, *args, **kwargs)

        def _guarded_pd_read_parquet(path: Any, *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard:
                guard._in_guard = True
                try:
                    p = guard._validate(path, kwargs.get("filters"), kind="pd.read_parquet")
                    guard._record(p, kind="pd.read_parquet", filtered=bool(kwargs.get("filters")))
                finally:
                    guard._in_guard = False
            return orig_pd_read_parquet(path, *args, **kwargs)

        def _guarded_np_load(file: Any, *args: Any, **kwargs: Any) -> Any:
            if not guard._in_guard and isinstance(file, (str, os.PathLike)):
                guard._in_guard = True
                try:
                    p = guard._validate(file, kind="np.load")
                    guard._record(p, kind="np.load")
                finally:
                    guard._in_guard = False
            return orig_np_load(file, *args, **kwargs)

        builtins.open = _guarded_open  # type: ignore[assignment]
        Path.open = _guarded_path_open  # type: ignore[assignment]
        Path.read_bytes = _guarded_read_bytes  # type: ignore[assignment]
        Path.read_text = _guarded_read_text  # type: ignore[assignment]
        pq.read_table = _guarded_pq_read_table  # type: ignore[assignment]
        pq.ParquetFile = _guarded_pq_file  # type: ignore[assignment]
        pd.read_parquet = _guarded_pd_read_parquet  # type: ignore[assignment]
        np.load = _guarded_np_load  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import numpy as np
        import pandas as pd
        import pyarrow.parquet as pq

        if self._originals:
            builtins.open = self._originals["open"]
            Path.open = self._originals["Path.open"]
            Path.read_bytes = self._originals["Path.read_bytes"]
            Path.read_text = self._originals["Path.read_text"]
            pq.read_table = self._originals["pq.read_table"]
            pq.ParquetFile = self._originals["pq.ParquetFile"]
            pd.read_parquet = self._originals["pd.read_parquet"]
            np.load = self._originals["np.load"]
            self._originals.clear()

        # Deduplicate repeated reads of identical (path, kind, filtered) while preserving order
        seen: set[tuple[str, str, bool]] = set()
        uniq_reads: list[dict[str, Any]] = []
        for r in self.records:
            k = (r["path"], r["kind"], bool(r["filtered"]))
            if k not in seen:
                seen.add(k)
                uniq_reads.append(r)

        receipt = {
            "schema": self.SCHEMA,
            "intercepted_hooks": [
                "builtins.open",
                "Path.open",
                "Path.read_bytes",
                "Path.read_text",
                "pq.read_table",
                "pq.ParquetFile",
                "pd.read_parquet",
                "np.load",
            ],
            "n_reads_total": len(self.records),
            "n_unique_reads": len(uniq_reads),
            "n_denied": len(self.denied),
            "casmi_files_read": 0,
            "sealed_1_3_read": 0,
            "dev_ids_count": len(self.dev_ids),
            "reads": uniq_reads,
            "denied": self.denied,
        }
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        self.receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
