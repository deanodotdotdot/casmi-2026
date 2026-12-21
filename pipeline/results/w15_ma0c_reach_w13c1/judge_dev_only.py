"""Run `pipeline/evaluation/judge.py` with the MA-0C strict dev04 read guards installed.

`judge.py lao --tier dev04` loads the dev04 cube itself (`DC.load_cube`) in its own process, where the
runner's guards do not apply. This bootstrap installs `strict_io.install_read_guards()` (exact dev04
`(dataset, molecule_id)` predicates pushed into every guarded parquet read, `DC.load_cube` replaced by
`strict_load_cube`) and then executes `judge.py` as `__main__` in the same process with the same
arguments. With `--out-json X`, the guard's read log is written to `X.guard.json`.

Usage: `.venv/bin/python -I pipeline/results/w15_ma0c_reach_w13c1/judge_dev_only.py lao --tier dev04 ...`
"""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0c_reach_w13c1 import strict_io  # noqa: E402

JUDGE = ROOT / "pipeline" / "evaluation" / "judge.py"


def _guard_out_path(argv: list[str]) -> Path | None:
    if "--out-json" in argv:
        i = argv.index("--out-json")
        if i + 1 < len(argv):
            return Path(argv[i + 1] + ".guard.json")
    return None


def main() -> int:
    args = sys.argv[1:]
    strict_io.install_read_guards()
    sys.argv = [str(JUDGE), *args]
    code = 0
    try:
        runpy.run_path(str(JUDGE), run_name="__main__")
    except SystemExit as exc:
        code = int(exc.code or 0) if not isinstance(exc.code, str) else 1
    out = _guard_out_path(args)
    if out is not None:
        reads = [{**r, "path": str(Path(r["path"]).relative_to(strict_io.INPUTS)) if str(r["path"]).startswith(str(strict_io.INPUTS)) else r["path"]}
                 for r in strict_io.read_log()]
        opens = {k.replace(str(strict_io.INPUTS) + "/", ""): v for k, v in sorted(strict_io.open_log().items())}
        out.write_text(json.dumps({**strict_io.lock_receipt(), "reads": reads, "python_opens_under_data_roots": opens},
                                  indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
