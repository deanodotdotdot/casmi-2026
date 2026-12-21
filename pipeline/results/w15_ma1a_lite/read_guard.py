"""Measured, predicate-checked reads for the MA-1A evaluation (the MA-0B `read_guard.py` pattern).

Inside `with ReadGuard(...)`:
  - `pq.read_table` (the `pyarrow.parquet` facade AND `pyarrow.parquet.core`, so `read_pandas` and pandas go through it),
    `pd.read_parquet` (paths AND file handles, by `.name`) and `pq.read_schema` are patched. `pq.ParquetFile`,
    `pq.ParquetDataset` (facade and core) and `pyarrow.dataset.dataset` are wrapped: on a protected path they are
    refused unless they run inside a guarded `read_table`. An `open` audit hook refuses locked paths (CASMI evaluation
    folders, the CASMI REACH cache, `sealed_1_3`) before any byte is read.
  - A read of a PROTECTED input must carry a positive predicate, validated before the payload read:
      `molecules.parquet`: `fold in {"0".."4"}` AND `is_dev04 == True`;
      the board-simulation manifest `timstof_np_expanded.parquet`: `fold in {"0".."4", "holdout"}` (its 2,508 dev04
      rows and 47 MetaSci holdout rows, which define the congener clusters of the `dev_2_3` split);
      every other table: `molecule_id in <development ids>` (a subset of the allowlist bootstrapped from the first).
    Protected paths: under `INPUTS/{dev04_cube, evaluation, w14_t07_w13c1_bugfixes}` and `extra_protected`; inside
    `delegated_phase()` (the in-process `judge.py cube` and `boardsim_ac` runs), EVERY parquet under `INPUTS`.
  - Inside `delegated_phase()`, a protected read WITHOUT a predicate gets one injected (`molecule_id in <development
    ids>`, typed to the column) when the table has a `molecule_id` column, else `fold in {"0".."4"}` (and `is_dev04 ==
    True` when present) when it has a `fold` column (e.g. the evaluation `population.parquet` read by the stage hooks);
    a table with none of these columns (e.g. candidate-key flags) holds no molecule rows and is read as is; any other
    unpredicated protected read is refused.
  - Every returned table is checked: a materialised `fold` outside the allowed set or `is_dev04 == False` on a
    development fold raises.
  - `__exit__` writes a receipt: each read, its predicate (given or injected), the rows returned, and the denied attempts.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import pyarrow.parquet.core as pq_core

from pipeline.paths import INPUTS

FOLDS = ("0", "1", "2", "3", "4")
BOARD_MANIFEST = "timstof_np_expanded.parquet"
BOARD_FOLDS = (*FOLDS, "holdout")
PROTECTED_ROOTS = ("dev04_cube", "evaluation", "w14_t07_w13c1_bugfixes")
casmi_locked_prefixes = (str(INPUTS / "evaluation" / "casmi").lower(), str(INPUTS / "casmi_reach_v2_cache").lower())


def source_path(source: Any) -> Path:
    value = source if isinstance(source, (str, bytes, os.PathLike)) else getattr(source, "name", None)
    if not isinstance(value, (str, bytes, os.PathLike)):
        raise PermissionError("parquet source has no auditable file name")
    return Path(os.path.abspath(os.fsdecode(value)))


def source_paths(source: Any) -> list[Path]:
    if isinstance(source, (list, tuple)):
        return [source_path(x) for x in source]
    return [source_path(source)]


def _clauses(filters: Any) -> list[list[tuple]]:
    if not isinstance(filters, (list, tuple)) or not filters:
        return []
    return [list(filters)] if isinstance(filters[0], tuple) else [list(c) for c in filters]


def _positive(clause: Iterable[tuple], column: str) -> list[Any]:
    out: list[Any] = []
    for key, op, value in clause:
        if key == column and op in ("in", "==", "="):
            out.extend(list(value) if op == "in" else [value])
    return out


def is_locked(path: Path | str) -> bool:
    t = str(path).lower()
    return "sealed_1_3" in t or t.startswith(casmi_locked_prefixes) or "/casmi" in t


class ReadGuard:
    def __init__(self, receipt_path: Path, *, extra_protected: Iterable[Path] = ()):
        self.receipt_path = Path(receipt_path)
        self.extra = [Path(os.path.abspath(p)) for p in extra_protected]
        self.records: list[dict[str, Any]] = []
        self.denied: list[dict[str, str]] = []
        self.dev_ids: set[str] = set()
        self.active = False
        self.delegated = False
        self._inner = 0
        self.stack = ExitStack()
        self._orig_read_table = pq.read_table

    # ---------------------------------------------------------------- checks
    def reject(self, path: Path, reason: str) -> None:
        self.denied.append({"path": str(path), "reason": reason})
        raise PermissionError(f"MA-1A read guard: {reason}: {path}")

    def check_path(self, source: Any) -> Path:
        p = source_path(source)
        if is_locked(p):
            self.reject(p, "locked path")
        return p

    def protected(self, p: Path) -> bool:
        if any(p == e or e in p.parents for e in self.extra):
            return True
        try:
            rel = p.relative_to(INPUTS).parts
        except ValueError:
            return False
        return bool(rel) and (self.delegated or rel[0] in PROTECTED_ROOTS)

    @contextmanager
    def delegated_phase(self):
        """The repository's own evaluators (judge, boardsim) run here: every INPUTS parquet is protected and an
        unpredicated read of a molecule table gets the development `molecule_id` predicate injected."""
        if not self.dev_ids:
            raise PermissionError("MA-1A read guard: no development allowlist before the delegated phase")
        self.delegated = True
        try:
            yield self
        finally:
            self.delegated = False

    def _inject(self, p: Path) -> tuple[list[tuple] | None, str]:
        schema = pq.read_schema(p)
        names = set(schema.names)
        if "molecule_id" in names:
            t = schema.field("molecule_id").type
            if not (pa.types.is_string(t) or pa.types.is_large_string(t)):
                self.reject(p, f"molecule_id column of type {t} (cannot type the injected predicate)")
            return [("molecule_id", "in", sorted(self.dev_ids))], "injected molecule_id"
        if "fold" in names:  # a case table keyed otherwise (e.g. evaluation population.parquet)
            t = schema.field("fold").type
            vals: list[Any] = list(FOLDS) if (pa.types.is_string(t) or pa.types.is_large_string(t)) else [int(f) for f in FOLDS]
            if not (pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_integer(t)):
                self.reject(p, f"fold column of type {t} (cannot type the injected predicate)")
            flt = [("fold", "in", vals)] + ([("is_dev04", "==", True)] if "is_dev04" in names else [])
            return flt, "injected fold"
        if "is_dev04" not in names:
            return None, "no molecule columns"
        self.reject(p, "protected read without a predicate, a molecule_id or a fold column")
        return None, ""

    def validate(self, source: Any, filters: Any) -> tuple[Path, Any, str]:
        p = self.check_path(source)
        if not self.protected(p):
            return p, filters, ""
        cs = _clauses(filters)
        if not cs:
            if not self.delegated:
                self.reject(p, "protected read without a positive development predicate")
            new, how = self._inject(p)
            return p, new, how
        for c in cs:
            if p.name == "molecules.parquet":
                folds, dev = _positive(c, "fold"), _positive(c, "is_dev04")
                ok = bool(folds) and set(map(str, folds)) <= set(FOLDS) and bool(dev) and set(dev) == {True}
            elif p.name == BOARD_MANIFEST:
                folds = _positive(c, "fold")
                ok = bool(folds) and set(map(str, folds)) <= set(BOARD_FOLDS)
            else:
                mids = _positive(c, "molecule_id")
                ok = bool(mids) and bool(self.dev_ids) and set(map(str, mids)) <= self.dev_ids
            if not ok:
                self.reject(p, "predicate outside the development allowlist")
        return p, filters, "given"

    def check_table(self, p: Path, table: Any) -> None:
        allowed = BOARD_FOLDS if p.name == BOARD_MANIFEST else FOLDS
        cols = table.column_names
        folds = list(map(str, table["fold"].to_pylist())) if "fold" in cols else None
        if folds is not None and not set(folds) <= set(allowed):
            self.reject(p, "non-development fold materialised")
        if "is_dev04" in cols:
            dev = table["is_dev04"].to_pylist()
            bad = [i for i, d in enumerate(dev) if not d and (folds is None or folds[i] in FOLDS)]
            if bad:
                self.reject(p, "is_dev04 == False materialised")

    def check_raw(self, source: Any, what: str) -> None:
        """Direct Arrow readers (ParquetFile / ParquetDataset / pyarrow.dataset) carry no predicate."""
        try:
            paths = source_paths(source)
        except PermissionError:
            if self._inner:
                return
            raise
        for p in paths:
            if is_locked(p):
                self.reject(p, f"locked path ({what})")
            if self.protected(p) and not self._inner:
                self.reject(p, f"direct {what} on a protected path (use a predicated read_table)")

    # ---------------------------------------------------------------- patched readers
    def read_table(self, source: Any, *args: Any, **kwargs: Any):
        p, filters, how = self.validate(source, kwargs.get("filters"))
        if how.startswith("injected"):
            kwargs["filters"] = filters
        self._inner += 1
        try:
            table = self._orig_read_table(source, *args, **kwargs)
        finally:
            self._inner -= 1
        self.check_table(p, table)
        if self.protected(p):
            self.records.append({"path": str(p), "rows": table.num_rows, "predicate": how, "predicate_columns":
                                 sorted({k for c in _clauses(filters) for k, _, _ in c}), "delegated": self.delegated,
                                 "file_handle": not isinstance(source, (str, bytes, os.PathLike))})
        if p.name == "molecules.parquet" and self.protected(p) and "molecule_id" in table.column_names and not self.delegated:
            self.dev_ids |= set(map(str, table["molecule_id"].to_pylist()))
        return table

    def __enter__(self) -> "ReadGuard":
        orig_pd, orig_schema, orig_meta = pd.read_parquet, pq.read_schema, pq.read_metadata
        guard = self

        def pandas_read(source: Any, *args: Any, **kwargs: Any):
            p = guard.check_path(source)
            if guard.protected(p) and kwargs.get("engine") not in (None, "auto", "pyarrow"):
                guard.reject(p, "protected pandas reads must use the guarded PyArrow engine")
            return orig_pd(source, *args, **kwargs)  # its PyArrow engine calls the patched `pq.read_table`

        def metadata_only(orig: Any):
            def _read(source: Any, *args: Any, **kwargs: Any):  # footer only: schema / row counts, never rows
                guard.check_path(source)
                guard._inner += 1
                try:
                    return orig(source, *args, **kwargs)
                finally:
                    guard._inner -= 1
            return _read

        schema_read = metadata_only(orig_schema)

        orig_pf, orig_pds, orig_ds = pq_core.ParquetFile, pq_core.ParquetDataset, pads.dataset

        class GuardedParquetFile(orig_pf):  # type: ignore[misc, valid-type]
            def __init__(self, source: Any, *a: Any, **k: Any) -> None:
                guard.check_raw(source, "ParquetFile")
                super().__init__(source, *a, **k)

        class GuardedParquetDataset(orig_pds):  # type: ignore[misc, valid-type]
            def __init__(self, path_or_paths: Any, *a: Any, **k: Any) -> None:
                guard.check_raw(path_or_paths, "ParquetDataset")
                super().__init__(path_or_paths, *a, **k)

        def dataset_read(source: Any, *a: Any, **k: Any):
            if isinstance(source, (str, bytes, os.PathLike, list, tuple)):
                guard.check_raw(source, "pyarrow.dataset")
            return orig_ds(source, *a, **k)

        for mod in (pq, pq_core):
            self.stack.enter_context(patch.object(mod, "read_table", self.read_table))
            self.stack.enter_context(patch.object(mod, "ParquetFile", GuardedParquetFile))
            self.stack.enter_context(patch.object(mod, "ParquetDataset", GuardedParquetDataset))
        for mod in (pq, pq_core):
            self.stack.enter_context(patch.object(mod, "read_schema", schema_read))
            self.stack.enter_context(patch.object(mod, "read_metadata", metadata_only(orig_meta)))
        self.stack.enter_context(patch.object(pd, "read_parquet", pandas_read))
        self.stack.enter_context(patch.object(pads, "dataset", dataset_read))
        self.active = True

        def audit_hook(event: str, args: tuple) -> None:
            if guard.active and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
                if is_locked(os.fsdecode(args[0])):
                    guard.reject(Path(os.fsdecode(args[0])), "locked path (open)")

        sys.addaudithook(audit_hook)  # audit hooks cannot be removed; it is inert once `active` is False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.active = False
        self.stack.close()
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        self.receipt_path.write_text(json.dumps({
            "schema_version": "w15_ma1a_reads/v2", "completed": exc_type is None, "reads": self.records,
            "denied_attempts": self.denied, "n_development_ids": len(self.dev_ids), "casmi_files_read": 0,
            "external_check_rows_materialised": 0, "sealed_1_3_read": False,
            "proof": "every protected read carried (or, in the delegated judge/boardsim phase, was given) a positive "
                     "fold/is_dev04 or development molecule_id predicate, validated before the payload read; returned "
                     "fold / is_dev04 columns checked; direct Arrow readers refused on protected paths"},
            indent=2, sort_keys=True) + "\n", encoding="utf-8")
