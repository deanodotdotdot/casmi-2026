"""Strict dev-only read guards for the MA-0C (Wave 15) runners (guard v2, 6 Dec 2026).

`install_read_guards()` covers the Python-visible read paths below and logs each one. Arrow opens files in C++,
which the audit hook cannot see, so a read through `pa.memory_map` / `pyarrow.ipc` or `pyarrow.dataset` is not
logged (the MA-0C path reads no evaluation rows that way; the boardsim candidate index is a key-level file):

  * `pyarrow.parquet.read_table`. pandas' `read_parquet` opens a local file itself and passes a file
    handle; the guard resolves the handle (or any source with a `.name`/`.path`) back to its path, so
    pandas reads get the same treatment as path reads. A source that cannot be resolved is logged as
    `unresolved_source` and counted in the receipt.
  * For a parquet file under the data roots (`INPUTS`, the main checkout's `build/`, and this
    checkout's `build/`), every predicate the file's columns allow is pushed into the read and
    AND-ed: `is_dev04 == True`, `fold in {0..4}`, and the exact dev04 `(dataset, molecule_id)` pairs
    as a disjunction over datasets (`molecule_id` or `case_id` alone when the file has no `dataset`
    column). Under `GUARDED_ROOTS` a file with none of these columns raises, unless it is a key-level
    or manifest file in `UNFILTERED_OK_NAMES`; elsewhere it is logged as `no_id_columns`.
  * `pyarrow.parquet.ParquetFile` (no row filter is possible) is logged as `parquet_file`, and
    `read_schema` / `read_metadata` get the path check.
  * A Python audit hook sees every `open`, `os.listdir`, `os.scandir` and `glob.glob` of the process:
    a path that names CASMI or `sealed_1_3` raises before it is opened, and every open under the
    data roots is logged.

`lock_receipt()` is computed from these logs, not declared: it counts forbidden attempts, reads that
carried no dev04 row predicate, and unresolved sources.

`strict_load_cube` reads `base_candidates.parquet` and every channel (all carry `dataset`,
`molecule_id`, `key`, `orig_row`) with the same pushed-down pair predicate, then checks that each
channel's identifier columns equal the base's row by row. No row outside folds 0..4 is ever
materialized, in Arrow or pandas. The `boardsim_ac` manifest parquet carries `is_dev04`, `fold`,
`dataset` and `molecule_id`, so it gets the same predicate (all 2,508 manifest rows are dev04 rows; the
cluster split labels 607 of them `sealed_1_3`). The runners call `filter_manifest_by_split(split="dev_2_3")`
immediately and never score `sealed_1_3` rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.paths import INPUTS

DEV_FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")
CUBE_DIR = INPUTS / "dev04_cube"
GUARDED_ROOTS: tuple[Path, ...] = (
    INPUTS / "dev04_cube",
    INPUTS / "track2_reach_v2",
    INPUTS / "eval_boardsim_ac",
    INPUTS / "evaluation",
    INPUTS / "w14_t13_vouch_cache",
    INPUTS / "w14_t07_w13c1_bugfixes",
    INPUTS / "w13c1_subformula_v2",
    INPUTS / "evaluation_runs",
)
DATA_ROOTS: tuple[Path, ...] = (INPUTS, Path(__file__).resolve().parents[3] / "build")
FORBIDDEN_TOKENS: tuple[str, ...] = ("casmi", "sealed_1_3")
# Files that are not per-query data: keyed by candidate key or global manifests.
UNFILTERED_OK_NAMES: frozenset[str] = frozenset({
    "candidate_index_flags.parquet",
    "parent_smiles_map.parquet",
    "timstof_np_expanded.parquet",
    # T27 external reference library (library spectra keyed by InChIKey; no query molecules, no folds).
    "extlib_gapfill_0iso.parquet",
})
V1_GUARDED_ROOTS: tuple[Path, ...] = GUARDED_ROOTS[:-1]  # guard v1 had no `evaluation_runs` root

_STATE: dict[str, Any] = {"installed": False, "orig": None, "ids": None, "pairs": None, "reads": [],
                          "opens": {}, "forbidden_attempts": [], "hook": False}
# Pushed-down rules carry at least one of these; any other logged parquet read holds no dev04 row filter.
ROW_FILTER_RULES: frozenset[str] = frozenset({"is_dev04", "fold", "dataset+molecule_id", "dataset+case_id", "dataset_id+case_id",
                                               "dataset_id+molecule_id", "molecule_id", "case_id"})


def assert_path_allowed(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in s:
            _STATE["forbidden_attempts"].append(str(path))
            raise PermissionError(f"MA-0C evaluation lock: refusing to read {path!r} (contains {tok!r})")


def _under(path: Path, roots: Iterable[Path]) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            rp.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _source_path(source: Any) -> Path | None:
    if isinstance(source, (str, Path)):
        return Path(source)
    for attr in ("name", "path"):
        v = getattr(source, attr, None)
        if isinstance(v, (str, Path)) and str(v) and Path(v).is_file():
            return Path(v)
    return None


def _is_guarded(path: Path) -> bool:
    return _under(path, GUARDED_ROOTS)


def load_dev04_molecules(columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Read `molecules.parquet` with the `is_dev04 == True` predicate inside the read."""
    path = CUBE_DIR / "molecules.parquet"
    assert_path_allowed(path)
    reader = _STATE["orig"] or pq.read_table
    tbl = reader(path, columns=list(columns) if columns else None, filters=[("is_dev04", "==", True)])
    _STATE["reads"].append({"path": str(path), "rule": "is_dev04"})
    df = tbl.to_pandas()
    if "fold" in df.columns:
        bad = ~df["fold"].astype(str).isin(DEV_FOLDS)
        if bool(bad.any()):
            raise RuntimeError(f"{int(bad.sum())} molecules outside folds 0..4 survived the is_dev04 predicate")
    return df


def dev04_pairs() -> set[tuple[str, str]]:
    if _STATE["pairs"] is None:
        m = load_dev04_molecules(columns=["dataset", "molecule_id", "fold", "is_dev04"])
        _STATE["pairs"] = set(zip(m["dataset"].astype(str), m["molecule_id"].astype(str)))
        _STATE["ids"] = sorted({mid for _, mid in _STATE["pairs"]})
    return _STATE["pairs"]


def dev04_ids() -> list[str]:
    dev04_pairs()
    return _STATE["ids"]


def _ids_by_dataset() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ds, mid in sorted(dev04_pairs()):
        out.setdefault(ds, []).append(mid)
    return out


def dev04_predicate(schema: pa.Schema) -> tuple[list[list[tuple]], str] | None:
    """DNF predicate (list of AND-clauses) restricting a file to dev04 rows, or None if no column allows it."""
    names = set(schema.names)
    common: list[tuple] = []
    rules: list[str] = []
    if "is_dev04" in names:
        common.append(("is_dev04", "==", True))
        rules.append("is_dev04")
    if "fold" in names:
        ftype = schema.field("fold").type
        vals = list(DEV_FOLDS) if pa.types.is_string(ftype) or pa.types.is_large_string(ftype) else [int(x) for x in DEV_FOLDS]
        common.append(("fold", "in", vals))
        rules.append("fold")
    for dcol, idc in (("dataset", "molecule_id"), ("dataset", "case_id"), ("dataset_id", "case_id"), ("dataset_id", "molecule_id")):
        if dcol in names and idc in names:
            rules.append(f"{dcol}+{idc}")
            return [common + [(dcol, "==", ds), (idc, "in", ids)] for ds, ids in _ids_by_dataset().items()], "&".join(rules)
    for idc in ("molecule_id", "case_id"):
        if idc in names:
            rules.append(idc)
            return [common + [(idc, "in", dev04_ids())]], "&".join(rules)
    if common:
        return [common], "&".join(rules)
    return None


def _and_dnf(pred: list[list[tuple]], filters: Any) -> list[list[tuple]]:
    if filters is None:
        return pred
    if isinstance(filters, list) and filters and isinstance(filters[0], tuple):
        return [c + list(filters) for c in pred]
    if isinstance(filters, list) and filters and isinstance(filters[0], list):
        return [c + list(f) for c in pred for f in filters]
    raise ValueError("unsupported filters form under strict dev04 guard")


def _guarded_read_table(source: Any, *args: Any, **kwargs: Any) -> pa.Table:
    orig = _STATE["orig"]
    path = _source_path(source)
    if path is None:
        _STATE["reads"].append({"path": f"<{type(source).__name__}>", "rule": "unresolved_source"})
        return orig(source, *args, **kwargs)
    assert_path_allowed(path)
    if not _under(path, DATA_ROOTS):
        return orig(source, *args, **kwargs)
    via_handle = not isinstance(source, (str, Path))
    # Guard v1 filtered only path sources under its roots; record which reads it would have missed.
    _STATE["v1_missed"] = _STATE.get("v1_missed", set())
    if via_handle or not _under(path, V1_GUARDED_ROOTS):
        _STATE["v1_missed"].add(f"{path}|{'pandas_file_handle' if via_handle else 'outside_v1_roots'}")
    # Read by path (a pandas file handle is resolved back to its file), with the predicate pushed down.
    filters = kwargs.pop("filters", None)
    kwargs.pop("filesystem", None)
    pred = dev04_predicate(_STATE["orig_schema"](path))
    if pred is None:
        if path.name in UNFILTERED_OK_NAMES:
            _STATE["reads"].append({"path": str(path), "rule": "no_query_rows"})
        elif _is_guarded(path):
            raise PermissionError(
                f"MA-0C evaluation lock: {path} has no is_dev04/fold/dataset/molecule_id/case_id column"
            )
        else:
            _STATE["reads"].append({"path": str(path), "rule": "no_id_columns"})
        return orig(str(path), *args, filters=filters, **kwargs)
    dnf, rule = pred
    _STATE["reads"].append({"path": str(path), "rule": rule})
    return orig(str(path), *args, filters=_and_dnf(dnf, filters), **kwargs)


def _audit_hook(event: str, args: tuple) -> None:
    if event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    raw = args[0] if args else None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if not isinstance(raw, (str, Path)):
        return
    p = Path(raw)
    if not _under(p, DATA_ROOTS):
        return  # source code and scratch files: the lock covers data, not module names
    assert_path_allowed(p.resolve())
    if event == "open":
        mode = args[1] if len(args) > 1 else "r"
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            return
    key = f"{event}:{p.resolve()}"
    _STATE["opens"][key] = _STATE["opens"].get(key, 0) + 1


ID_COLUMNS: tuple[str, ...] = ("dataset", "molecule_id", "key", "orig_row")


def strict_load_cube(cube_dir: Any = None, *, channels: Any = None, verify_hashes: bool = False):
    """Drop-in replacement for `dev04_cube.load_cube` that reads only dev04 (folds 0..4) rows.

    The exact `(dataset, molecule_id)` predicate is pushed into every Arrow read; each channel's
    identifier columns must then equal the base's row by row (same filter, same file order).
    """
    import json

    from pipeline.evaluation import dev04_cube as DC

    cdir = DC.resolve_cube_dir(cube_dir)
    assert_path_allowed(cdir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    DC.assert_no_casmi(manifest.get("datasets", ()))
    molecules = load_dev04_molecules()
    reader = _STATE["orig"] or pq.read_table

    def _read(path: Path) -> pa.Table:
        assert_path_allowed(path)
        schema = pq.read_schema(path)
        missing = [c for c in ID_COLUMNS if c not in schema.names]
        if missing:
            raise PermissionError(f"MA-0C evaluation lock: {path} lacks id columns {missing}")
        dnf, _ = dev04_predicate(schema)
        return reader(path, filters=dnf)

    base_t = _read(cdir / "base_candidates.parquet")
    base_ids = {c: base_t.column(c) for c in ID_COLUMNS}
    got_pairs = set(zip(base_ids["dataset"].to_pylist(), base_ids["molecule_id"].to_pylist()))
    if not got_pairs <= dev04_pairs():
        raise RuntimeError("strict_load_cube: non-dev04 rows survived the pushed-down predicate")
    avail = manifest.get("channels", {})
    want = list(avail.keys()) if channels is None else list(channels)
    chans: dict[str, pd.DataFrame] = {}
    for cname in want:
        if cname not in avail:
            raise KeyError(f"channel {cname!r} not in cube {cdir}")
        cp = DC._check_within_dir(cdir, cdir / avail[cname]["path"])
        t = _read(cp)
        if t.num_rows != base_t.num_rows or not all(t.column(c).equals(base_ids[c]) for c in ID_COLUMNS):
            raise RuntimeError(f"channel {cname}: dev04 rows are not aligned with base_candidates")
        chans[cname] = t.to_pandas()
    _STATE["reads"].append({"path": str(cdir), "rule": "strict_load_cube_pushdown", "rows_kept": int(base_t.num_rows)})
    return manifest, molecules, base_t.to_pandas(), chans


def install_read_guards() -> None:
    """Install the strict read guards process-wide (idempotent)."""
    if _STATE["installed"]:
        return
    from pipeline.evaluation import dev04_cube as DC

    _STATE["orig"] = pq.read_table
    _STATE["orig_schema"] = pq.read_schema
    orig_meta = pq.read_metadata
    orig_pf = pq.ParquetFile

    def _read_schema(where: Any, *a: Any, **k: Any) -> pa.Schema:
        p = _source_path(where)
        if p is not None:
            assert_path_allowed(p)
        return _STATE["orig_schema"](where, *a, **k)

    def _read_metadata(where: Any, *a: Any, **k: Any) -> Any:
        p = _source_path(where)
        if p is not None:
            assert_path_allowed(p)
        return orig_meta(where, *a, **k)

    class _LoggedParquetFile(orig_pf):  # type: ignore[misc, valid-type]
        def __init__(self, source: Any, *a: Any, **k: Any) -> None:
            p = _source_path(source)
            if p is None:
                _STATE["reads"].append({"path": f"<{type(source).__name__}>", "rule": "unresolved_source"})
            else:
                assert_path_allowed(p)
                if _under(p, DATA_ROOTS):
                    _STATE["reads"].append({"path": str(p), "rule": "parquet_file"})
            super().__init__(source, *a, **k)

    pq.read_table = _guarded_read_table  # type: ignore[assignment]
    pq.read_schema = _read_schema  # type: ignore[assignment]
    pq.read_metadata = _read_metadata  # type: ignore[assignment]
    pq.ParquetFile = _LoggedParquetFile  # type: ignore[misc]
    DC.load_cube = strict_load_cube  # type: ignore[assignment]
    if not _STATE["hook"]:
        import sys

        sys.addaudithook(_audit_hook)
        _STATE["hook"] = True
    _STATE["installed"] = True
    dev04_pairs()


def read_log() -> list[dict[str, Any]]:
    return list(_STATE["reads"])


def open_log() -> dict[str, int]:
    return dict(_STATE["opens"])


def lock_receipt() -> dict[str, Any]:
    """Measured from the guard logs. `external_check_read` is False only when every parquet read under
    the data roots carried a dev04 row predicate (or is a key-level file in `UNFILTERED_OK_NAMES`) and
    every non-parquet open under the data roots is a manifest, index or model file (see
    `non_parquet_opens`, listed in full for the reader to check)."""
    reads = read_log()
    names = [r["path"].lower() for r in reads] + [k.lower() for k in _STATE["opens"]]
    casmi = sum("casmi" in s for s in names)
    sealed = sum("sealed_1_3" in s for s in names)
    rowless = [r for r in reads if r["rule"] not in ("no_query_rows", "strict_load_cube_pushdown")
               and not (set(r["rule"].split("&")) & ROW_FILTER_RULES)]
    data_opens = sorted({k.split(":", 1)[1] for k in _STATE["opens"] if k.startswith("open:")})
    non_parquet = [o for o in data_opens if not o.endswith(".parquet")]
    risky = [o for o in non_parquet if not o.endswith((".json", ".pt", ".npz", ".npy", ".txt", ".md"))]
    return {
        "guard_version": 2,
        "casmi_files_read": int(casmi),
        "sealed_1_3_read": bool(sealed),
        "forbidden_attempts": len(_STATE["forbidden_attempts"]),
        "external_check_read": bool(rowless or risky),
        "parquet_reads_without_row_predicate": [{"path": r["path"], "rule": r["rule"]} for r in rowless],
        "unresolved_sources": sum(r["rule"] == "unresolved_source" for r in reads),
        "non_parquet_opens": non_parquet,
        "guarded_reads": len(reads),
        "read_paths": sorted({f"{_rel(r['path'])} [{r['rule']}]" for r in reads}),
        "reads_guard_v1_did_not_filter": sorted(f"{_rel(s.split('|')[0])} [{s.split('|')[1]}]" for s in _STATE.get("v1_missed", ())),
        "dev04_molecules": len(dev04_pairs()),
    }


def _rel(path: str) -> str:
    for root in DATA_ROOTS:
        if path.startswith(str(root) + "/"):
            return path[len(str(root)) + 1:]
    return path
