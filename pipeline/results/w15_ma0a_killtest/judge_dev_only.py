"""Run `pipeline/evaluation/judge.py` with every dev04 cube read limited to folds 0..4 inside the read.

`judge.py` loads the cube only through `dev04_cube.load_cube`. This wrapper replaces that function, in the judge's
own process, with a loader that pushes `fold in {"0".."4"}` into the molecules read and the dev molecule ids into the
base and every channel read (checking row alignment), and installs `read_guard` (the fold 0..4 molecule ids pushed into
every other parquet read keyed by `molecule_id` or `case_id`, e.g. the frozen baseline table and the evaluation
population and answers tables), so no row outside folds
0..4 is materialized. It then runs
`judge.py` as `__main__` with the same arguments. With `--out-json X` it also writes `X.guard.json`, which records each
cube read and every parquet read of the process (path, has molecule_id, predicate pushed).

Usage: .venv/bin/python -I pipeline/results/w15_ma0a_killtest/judge_dev_only.py cube --tier dev04 ... --out-json X
"""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.results.w15_ma0a_killtest import read_guard  # noqa: E402

DEV_FOLDS = ["0", "1", "2", "3", "4"]
READS: list[dict] = []


def load_cube_dev_only(cube_dir=None, *, channels=None, verify_hashes=False):
    cdir = DC.resolve_cube_dir(cube_dir)
    if verify_hashes:
        DC.verify_cube(cdir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    DC.assert_no_casmi(manifest.get("datasets", ()))
    molecules = pq.read_table(cdir / "molecules.parquet", filters=[("fold", "in", DEV_FOLDS)]).to_pandas()
    if not set(molecules["fold"].astype(str)) <= set(DEV_FOLDS):
        raise RuntimeError("non-dev fold leaked through the molecules read")
    mids = sorted(set(molecules["molecule_id"].astype(str)))
    filt = [("molecule_id", "in", mids)]
    base = pq.read_table(cdir / "base_candidates.parquet", filters=filt).to_pandas()
    avail = manifest.get("channels", {})
    want = list(avail.keys()) if channels is None else list(channels)
    chans = {}
    for cname in want:
        if cname not in avail:
            raise KeyError(f"channel {cname!r} not in cube {cdir}")
        cdf = pq.read_table(cdir / avail[cname]["path"], filters=filt).to_pandas()
        for col in ("dataset", "molecule_id", "key", "orig_row"):
            if col in cdf.columns and not np.array_equal(cdf[col].to_numpy(), base[col].to_numpy()):
                raise RuntimeError(f"channel {cname} column {col} misaligned with base after the dev filter")
        chans[cname] = cdf
    READS.append({"cube_dir": str(cdir), "n_molecules": int(len(molecules)), "n_base_rows": int(len(base)),
                  "channels": sorted(chans), "folds": sorted(set(molecules["fold"].astype(str)))})
    return manifest, molecules, base, chans


def main() -> int:
    read_guard.install()  # every other parquet read with molecule_id (e.g. the frozen baseline table) is filtered too
    DC.load_cube = load_cube_dev_only
    argv = sys.argv[1:]
    out_json = argv[argv.index("--out-json") + 1] if "--out-json" in argv else None
    sys.argv = [str(ROOT / "pipeline/evaluation/judge.py"), *argv]
    code = 0
    try:
        runpy.run_path(str(ROOT / "pipeline/evaluation/judge.py"), run_name="__main__")
    except SystemExit as exc:
        code = int(exc.code or 0)
    if out_json:
        rs = read_guard.summary()
        Path(out_json + ".guard.json").write_text(json.dumps(
            {"wrapper": "judge_dev_only.py", "cube_reads": READS, "all_reads": [list(p) for p in rs["paths"]],
             "n_reads": rs["n_reads"], "all_molecule_reads_guarded": rs["all_molecule_reads_guarded"],
             "n_allowed_molecules": rs["n_allowed_molecules"]}, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
