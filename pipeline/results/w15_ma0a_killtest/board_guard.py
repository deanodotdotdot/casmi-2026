"""Read guard for `boardsim_ac` contexts: predicates pushed INTO every read the board context makes (0 CU).

`install(allowed)` must be called after `BAD.filter_manifest_by_split(..., split="dev_2_3")` and before
`BAC.BoardSimContext(...)`. It changes, in this process only:

  * `dev04_cube.load_cube` -> `judge_dev_only.load_cube_dev_only` (fold 0..4 pushed into the molecules read; dev
    molecule ids pushed into the base and every channel read; row alignment checked);
  * `boardsim_ac.pq.read_table` and `boardsim_ac.pd.read_parquet` -> wrappers that add
    `("molecule_id", "in", <dev_2_3 manifest ids>)` (and `("dataset", "in", <dev_2_3 datasets>)`,
    `("fold", "in", 0..4)` when those columns exist) to the read's own `filters`, for every file that has a
    `molecule_id` column. These are the W13-C1 score cache, the Reach stage-2 scores, the Reach pools and the query
    spectra. Files without `molecule_id` (candidate-key flag tables) are read unchanged.

It does not change the manifest read itself: `build_timstof_np_expanded_manifest()` followed at once by
`filter_manifest_by_split(..., "dev_2_3")` is the pattern the coordinator sanctioned (board post #14), because the
congener-cluster split is computed from the whole manifest. No `sealed_1_3` row is scored, printed or inspected.
Every guarded read is logged in `READS`.
"""
from __future__ import annotations

from pathlib import Path
import sys

from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as _pd  # noqa: E402
import pyarrow.parquet as _pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.results.w15_ma0a_killtest import judge_dev_only as JDO  # noqa: E402
from pipeline.results.w15_ma0a_killtest import read_guard  # noqa: E402

DEV_FOLDS = ["0", "1", "2", "3", "4"]
READS: list[dict[str, Any]] = []


def _filters(path: Any, mids: list[str], dss: list[str], user_filters: Any) -> list | None:
    names = set(_pq.read_schema(path).names)
    if "molecule_id" not in names:
        return user_filters
    f = list(user_filters or [])
    f.append(("molecule_id", "in", mids))
    if "dataset" in names:
        f.append(("dataset", "in", dss))
    if "fold" in names:
        f.append(("fold", "in", DEV_FOLDS))
    return f


class _GuardPQ:
    def __init__(self, mids: list[str], dss: list[str]) -> None:
        self._mids, self._dss = mids, dss

    def read_table(self, source: Any, *args: Any, filters: Any = None, **kw: Any):
        f = _filters(source, self._mids, self._dss, filters)
        t = _pq.read_table(source, *args, filters=f, **kw)
        READS.append({"via": "pq.read_table", "path": str(source), "has_molecule_id": "molecule_id" in _pq.read_schema(source).names,
                      "guarded": f is not filters, "rows": int(t.num_rows)})
        return t

    def __getattr__(self, name: str) -> Any:
        return getattr(_pq, name)


class _GuardPD:
    def __init__(self, mids: list[str], dss: list[str]) -> None:
        self._mids, self._dss = mids, dss

    def read_parquet(self, path: Any, *args: Any, filters: Any = None, **kw: Any):
        f = _filters(path, self._mids, self._dss, filters)
        df = _pd.read_parquet(path, *args, filters=f, **kw)
        READS.append({"via": "pd.read_parquet", "path": str(path), "has_molecule_id": "molecule_id" in _pq.read_schema(path).names,
                      "guarded": f is not filters, "rows": int(len(df))})
        return df

    def __getattr__(self, name: str) -> Any:
        return getattr(_pd, name)


def install(manifest_dev: _pd.DataFrame) -> dict[str, Any]:
    mids = sorted(set(manifest_dev["molecule_id"].astype(str)))
    dss = sorted(set(manifest_dev["dataset"].astype(str)))

    def load_cube_logged(*a: Any, **k: Any):
        out = JDO.load_cube_dev_only(*a, **k)
        READS.append({"via": "dev04_cube.load_cube", "path": "dev04_cube", "guarded": True,
                      "rows": int(len(out[2])), "n_molecules": int(len(out[1])),
                      "folds": sorted(set(out[1]["fold"].astype(str)))})
        return out

    read_guard.install()  # process-wide: fold 0..4 molecule ids pushed into every read that has molecule_id
    DC.load_cube = load_cube_logged
    BAC.pq = _GuardPQ(mids, dss)
    BAC.pd = _GuardPD(mids, dss)
    return {"n_allowed_molecules": len(mids), "datasets": dss}
