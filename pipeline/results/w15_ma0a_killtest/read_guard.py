"""Process-wide read guard for MA-0A: every parquet read keyed by molecule keeps only allowed molecules.

`install(allowed_mids)` replaces `pyarrow.parquet.read_table` and `pandas.read_parquet` in the current process. For
any source whose schema has a molecule key column (`molecule_id`, or `case_id` in the evaluation catalog's
`population` / `answers` tables, whose case ids are the cube molecule ids), it adds `(<key>, "in", allowed)` (and
`("fold", "in", 0..4)` when a `fold` column exists) to the read's own `filters`, so no other row is materialized.
Sources without a key column (library tables, candidate-key flag tables) are read unchanged. File handles (which pandas passes to
pyarrow) are handled: their schema is read from the footer and the handle is rewound.

Every read is appended to `READS` (path, whether it has a molecule key column (`has_molecule_id`), whether a predicate was pushed, rows), and
`dump(path)` writes that trace. `allowed_mids` is the fold 0..4 molecule id set of the dev04 cube, read with the fold
predicate inside the read (`dev_molecule_ids()`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

DEV_FOLDS = ["0", "1", "2", "3", "4"]
READS: list[dict[str, Any]] = []
_ORIG = {"read_table": pq.read_table, "read_parquet": pd.read_parquet}
_STATE: dict[str, Any] = {"mids": None}


def dev_molecule_ids() -> list[str]:
    from pipeline.evaluation import dev04_cube as DC

    cdir = DC.resolve_cube_dir(None)
    t = _ORIG["read_table"](cdir / "molecules.parquet", columns=["molecule_id", "fold"], filters=[("fold", "in", DEV_FOLDS)])
    if set(t.column("fold").to_pylist()) - set(DEV_FOLDS):
        raise RuntimeError("non-dev fold in the molecules read")
    return sorted(set(t.column("molecule_id").to_pylist()))


def _names(source: Any) -> list[str]:
    if isinstance(source, (str, os.PathLike)):
        return list(pq.read_schema(source).names)
    pos = source.tell() if hasattr(source, "tell") else None
    names = list(pq.ParquetFile(source).schema_arrow.names)
    if pos is not None:
        source.seek(pos)
    return names


KEY_COLUMNS = ("molecule_id", "case_id")


def _push(source: Any, filters: Any) -> tuple[Any, bool, bool]:
    names = _names(source)
    key = next((k for k in KEY_COLUMNS if k in names), None)
    if key is None or _STATE["mids"] is None:
        return filters, key is not None, False
    extra = [(key, "in", _STATE["mids"])] + ([("fold", "in", DEV_FOLDS)] if "fold" in names else [])
    if filters and isinstance(filters[0], list):  # DNF form: AND our predicates into every disjunct
        return [list(c) + extra for c in filters], True, True
    return list(filters or []) + extra, True, True


def _read_table(source: Any, *args: Any, filters: Any = None, **kw: Any):
    f, has_mid, pushed = _push(source, filters)
    t = _ORIG["read_table"](source, *args, filters=f, **kw)
    READS.append({"via": "pyarrow.parquet.read_table", "path": str(getattr(source, "name", source)),
                  "has_molecule_id": has_mid, "guarded": pushed, "rows": int(t.num_rows)})
    return t


def _read_parquet(path: Any, *args: Any, filters: Any = None, **kw: Any):
    f, has_mid, pushed = _push(path, filters)
    df = _ORIG["read_parquet"](path, *args, filters=f, **kw)
    READS.append({"via": "pandas.read_parquet", "path": str(path), "has_molecule_id": has_mid, "guarded": pushed,
                  "rows": int(len(df))})
    return df


def install(allowed_mids: list[str] | None = None) -> int:
    _STATE["mids"] = sorted(set(allowed_mids if allowed_mids is not None else dev_molecule_ids()))
    pq.read_table = _read_table
    pd.read_parquet = _read_parquet
    return len(_STATE["mids"])


def summary() -> dict[str, Any]:
    mol = [r for r in READS if r["has_molecule_id"]]
    return {"n_reads": len(READS), "n_molecule_reads": len(mol), "all_molecule_reads_guarded": all(r["guarded"] for r in mol),
            "n_allowed_molecules": len(_STATE["mids"] or []),
            "paths": sorted({(r["path"], r["has_molecule_id"], r["guarded"]) for r in READS})}


def dump(path: str | Path) -> None:
    s = summary()
    s["paths"] = [list(p) for p in s["paths"]]
    Path(path).write_text(json.dumps({**s, "reads": READS}, indent=1, default=str) + "\n", encoding="utf-8")
