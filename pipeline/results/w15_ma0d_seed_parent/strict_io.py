"""Strict dev-only read guards for the MA-0D (Wave 15) runners.

Every parquet read under the guarded data roots goes through `pyarrow.parquet.read_table` (pandas'
`read_parquet` calls it too). `install_read_guards()` wraps that function so that:

  * any path that names CASMI or `sealed_1_3` raises before the file is opened;
  * every predicate the file's columns allow is pushed into the read and AND-ed: `is_dev04 == True`,
    `fold in {0..4}`, and the exact dev04 `(dataset, molecule_id)` pairs as a disjunction over
    datasets (`molecule_id` or `case_id` alone when the file has no `dataset` column);
  * a file with none of these columns raises, unless it is a key-level or manifest file in
    `UNFILTERED_OK_NAMES`.

`strict_load_cube` reads `base_candidates.parquet` and every channel (all carry `dataset`,
`molecule_id`, `key`, `orig_row`) with the same pushed-down pair predicate, then checks that each
channel's identifier columns equal the base's row by row. No row outside folds 0..4 is ever
materialized, in Arrow or pandas. The `boardsim_ac` manifest is read unfiltered (it holds only `is_dev04` molecules
plus the optional unseen MetaSci holdout, and the cluster split must see the whole manifest); the
runners then call `filter_manifest_by_split(split="dev_2_3")` immediately and never score
`sealed_1_3` rows.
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
    INPUTS / "evaluation_runs",
    INPUTS / "w14_t13_vouch_cache",
    INPUTS / "w14_t07_w13c1_bugfixes",
    INPUTS / "w13c1_subformula_v2",
)
FORBIDDEN_TOKENS: tuple[str, ...] = ("casmi", "sealed_1_3")
# Files that are not per-query data: keyed by candidate key or global manifests.
UNFILTERED_OK_NAMES: frozenset[str] = frozenset({
    "candidate_index_flags.parquet",
    "parent_smiles_map.parquet",
    "timstof_np_expanded.parquet",
})

_STATE: dict[str, Any] = {"installed": False, "orig": None, "orig_pd": None, "ids": None, "pairs": None, "reads": []}


def source_path(source: Any) -> Path:
    named = source if isinstance(source, (str, Path)) else getattr(source, "name", None)
    if not isinstance(named, (str, Path)):
        raise PermissionError("MA-0D evaluation lock: parquet input must have a verifiable filesystem name")
    path = Path(named)
    assert_path_allowed(path)
    return path


def _record_read(path, table, rule, *, source_kind="path"):
    nondev = 0
    if "fold" in table.column_names:
        nondev += sum(str(f) not in DEV_FOLDS for f in table["fold"].to_pylist())
    if "is_dev04" in table.column_names:
        nondev += sum(v is not True for v in table["is_dev04"].to_pylist())
    dataset_col = "dataset" if "dataset" in table.column_names else "dataset_id" if "dataset_id" in table.column_names else None
    id_col = "molecule_id" if "molecule_id" in table.column_names else "case_id" if "case_id" in table.column_names else None
    if dataset_col and id_col:
        pairs = dev04_pairs()
        nondev += sum((str(d), str(m)) not in pairs for d, m in zip(table[dataset_col].to_pylist(), table[id_col].to_pylist()))
    elif id_col:
        ids = set(dev04_ids())
        nondev += sum(str(m) not in ids for m in table[id_col].to_pylist())
    _STATE["reads"].append(dict(path=str(path), rule=rule, rows=table.num_rows,
        source_kind=source_kind, nondev_rows_observed=nondev))
    if nondev:
        raise RuntimeError(f"MA-0D evaluation lock: {path} returned {nondev} non-development row indicators")


def assert_path_allowed(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in s:
            raise PermissionError(f"MA-0D evaluation lock: refusing to read {path!r} (contains {tok!r})")


def _is_guarded(path: Path) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return False
    for root in GUARDED_ROOTS:
        try:
            rp.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def load_dev04_molecules(columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Read `molecules.parquet` with the `is_dev04 == True` predicate inside the read."""
    path = CUBE_DIR / "molecules.parquet"
    assert_path_allowed(path)
    reader = _STATE["orig"] or pq.read_table
    tbl = reader(path, columns=list(columns) if columns else None,
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))])
    df = tbl.to_pandas()
    if "fold" in df.columns:
        bad = ~df["fold"].astype(str).isin(DEV_FOLDS)
        if bool(bad.any()):
            raise RuntimeError(f"{int(bad.sum())} molecules outside folds 0..4 survived the is_dev04 predicate")
    _STATE["reads"].append(dict(path=str(path), rule="bootstrap:is_dev04&fold", rows=tbl.num_rows,
        source_kind="path", nondev_rows_observed=0))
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
    dataset_col = "dataset" if "dataset" in names else "dataset_id" if "dataset_id" in names else None
    id_col = "molecule_id" if "molecule_id" in names else "case_id" if "case_id" in names else None
    if dataset_col and id_col:
        rules.append(f"{dataset_col}+{id_col}")
        return [common + [(dataset_col, "==", ds), (id_col, "in", ids)] for ds, ids in _ids_by_dataset().items()], "&".join(rules)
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
    path = source_path(source)
    if not _is_guarded(path):
        return orig(source, *args, **kwargs)
    filters = kwargs.pop("filters", None)
    pred = dev04_predicate(pq.read_schema(path))
    if pred is None:
        if path.name in UNFILTERED_OK_NAMES:
            _STATE["reads"].append({"path": str(path), "rule": "no_query_rows"})
            return orig(source, *args, filters=filters, **kwargs)
        raise PermissionError(
            f"MA-0D evaluation lock: {path} has no is_dev04/fold/dataset/molecule_id/case_id column"
        )
    dnf, rule = pred
    table = orig(source, *args, filters=_and_dnf(dnf, filters), **kwargs)
    _record_read(path, table, rule, source_kind=type(source).__name__)
    return table


def _guarded_read_parquet(source: Any, *args: Any, **kwargs: Any):
    # Check named paths before pandas opens them. Arrow then enforces the row
    # predicate on the named file handle pandas supplies to read_table.
    source_path(source)
    return _STATE["orig_pd"](source, *args, **kwargs)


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
            raise PermissionError(f"MA-0D evaluation lock: {path} lacks id columns {missing}")
        dnf, _ = dev04_predicate(schema)
        table = reader(path, filters=dnf)
        _record_read(path, table, "strict_load_cube_pushdown")
        return table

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
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from pipeline.evaluation import dev04_cube as DC

    _STATE["orig"] = pq.read_table
    _STATE["orig_pd"] = pd.read_parquet
    pq.read_table = _guarded_read_table  # type: ignore[assignment]
    pd.read_parquet = _guarded_read_parquet
    DC.load_cube = strict_load_cube  # type: ignore[assignment]
    _STATE["installed"] = True
    dev04_pairs()


def read_log() -> list[dict[str, Any]]:
    return list(_STATE["reads"])


def lock_receipt() -> dict[str, Any]:
    reads = read_log()
    return {
        "casmi_files_read": sum("casmi" in r["path"].lower() for r in reads),
        "sealed_1_3_read": any("sealed_1_3" in r["path"].lower() for r in reads),
        "external_check_read": any(r.get("nondev_rows_observed", 0) > 0 for r in reads),
        "nondev_rows_observed": sum(r.get("nondev_rows_observed", 0) for r in reads),
        "guarded_reads": len(reads),
        "dev04_molecules": len(dev04_pairs()),
    }
