"""The numeric model-health gates, as code: check a checkpoint's `.record.json` before evaluation or merge.

Gate 1 (no silent no-op run): every module meant to adapt moved, relative L2 `||W_final - W_init|| / ||W_init||`
at least `MIN_REL_L2`. Gate 2 (no clamped scalar): every learnable scalar finished at least `CLAMP_HEADROOM` of its
range away from each clamp bound.

Record shape read here (other keys are ignored):
    {"rel_l2": {"<module>": float, ...},                 # movement per module meant to adapt
     "scalars": {"<name>": {"value": float, "min": float | None, "max": float | None}, ...},
     "expected_modules": ["<module>", ...],              # optional: each must appear in rel_l2
     "expected_scalars": ["<name>", ...]}                # optional: each must appear in scalars

Declared clamp bounds (`DECLARED_SCALAR_BOUNDS`): a scalar with one of these names must report exactly these bounds,
so a record cannot silently widen a clamp (MA-1A: `tau_fp`, `tau_h2` in [0.2, 5.0]; MA-1A-Rxn: `rxn_mv_gate`).

    .venv/bin/python -I pipeline/model_health.py path/to/ckpt.record.json [...]   # exit 1 on any failure
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

MIN_REL_L2 = 0.01
CLAMP_HEADROOM = 0.05
DECLARED_SCALAR_BOUNDS: dict[str, tuple[float, float]] = {
    "tau_fp": (0.2, 5.0),
    "tau_h2": (0.2, 5.0),
    "rxn_mv_gate": (-0.95, 0.95),
}


def _near_bound(value: float, bound: float) -> bool:
    """Within CLAMP_HEADROOM of a bound: relative to the bound's magnitude (a temperature at 0.0102 vs 0.01 fails)."""
    scale = abs(bound) if bound != 0 else 1.0
    return abs(value - bound) <= CLAMP_HEADROOM * scale


def check_record(record: dict[str, Any]) -> list[str]:
    """Return the gate failures of one record; an empty list means it passes."""
    failures: list[str] = []
    moves = record.get("rel_l2")
    if not isinstance(moves, dict) or not moves:
        failures.append("rel_l2: missing; a training record must report per-module movement")
    else:
        for module, v in sorted(moves.items()):
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                failures.append(f"rel_l2[{module}]={v!r}: not a finite number")
            elif v < MIN_REL_L2:
                failures.append(f"rel_l2[{module}]={v:.4g} < {MIN_REL_L2}: module did not adapt (no-op run)")
    for module in record.get("expected_modules") or []:
        if not isinstance(moves, dict) or module not in moves:
            failures.append(f"rel_l2[{module}]: expected module missing from the record")
    for name in record.get("expected_scalars") or []:
        if name not in (record.get("scalars") or {}):
            failures.append(f"scalar {name}: expected scalar missing from the record")
    for name, s in sorted((record.get("scalars") or {}).items()):
        declared = DECLARED_SCALAR_BOUNDS.get(name)
        if declared is not None and (s.get("min") != declared[0] or s.get("max") != declared[1]):
            failures.append(f"scalar {name}: bounds [{s.get('min')}, {s.get('max')}] differ from declared {list(declared)}")
        value = s.get("value")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"scalar {name}={value!r}: not a finite number")
            continue
        for side in ("min", "max"):
            bound = s.get(side)
            if bound is not None and _near_bound(float(value), float(bound)):
                failures.append(f"scalar {name}={value:.6g} is within {CLAMP_HEADROOM:.0%} of its {side} bound {bound}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", nargs="+", type=Path)
    args = ap.parse_args(argv)
    bad = 0
    for path in args.records:
        failures = check_record(json.loads(path.read_text(encoding="utf-8")))
        print(f"{'FAIL' if failures else 'PASS'} {path}")
        for f in failures:
            print(f"  {f}")
        bad += bool(failures)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
