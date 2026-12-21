"""MA-0A: measure the T08 variance lock (`stdR == 1.0`) of the primary `fix3` reading (0 CU).

Runs the `w14_full` baseline and the A1 nested-OOF route (weights from `cube_readings.json`) through `cube_hook.py`
on the fold 0..4 cube, and records the hook's own `max_abs_std_ratio_err` for every (dataset, mode) call. The hook
raises above `1e-6`; this file records the measured values. Writes `std_lock_check.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.results.w15_ma0a_killtest import read_guard  # noqa: E402
from pipeline.results.w15_ma0a_killtest import ma0a_eval as E  # noqa: E402
from pipeline.results.w15_ma0a_killtest import cube_hook as H  # noqa: E402
from pipeline.results.w15_ma0a_killtest.run_cube_eval import ov  # noqa: E402

RES = Path(__file__).resolve().parent


def main() -> int:
    read_guard.install()
    cube = E.load_cube_dev04()
    chosen = json.loads((RES / "cube_readings.json").read_text(encoding="utf-8"))["A1"]["chosen_w_by_outer_fold"]
    out = {"spectral_base": "fix3", "runs": {}}
    for tag, o in {"w14_full": ov(), "A1_oof": ov(None, None, chosen), "d_oracle_stack_view_00": ov("view_00")}.items():
        H.LAST_STATS.clear()
        E.score_variant(cube, o)
        errs = {k: float(v.get("max_abs_std_ratio_err", float("nan"))) for k, v in H.LAST_STATS.items()}
        out["runs"][tag] = {"n_calls": len(errs), "max_abs_std_ratio_err": max(errs.values()), "by_call": errs}
    out["max_abs_std_ratio_err"] = max(r["max_abs_std_ratio_err"] for r in out["runs"].values())
    s = read_guard.summary()
    out["read_guard"] = {k: s[k] for k in ("n_reads", "n_molecule_reads", "all_molecule_reads_guarded", "n_allowed_molecules")}
    (RES / "std_lock_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(out["max_abs_std_ratio_err"], {k: r["n_calls"] for k, r in out["runs"].items()}, out["read_guard"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
