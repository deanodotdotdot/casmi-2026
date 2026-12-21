"""Bit-exactness of v1 on this branch against `main`'s module, on every dev04 cube row (folds 0-4 and the
external_check molecules the hook sees), in `noref`, `twins` and `nolib`.

`main`'s `batch_delta_net.py` is read from git (commit 9a561843, the start of this branch) into this checkout's
`build/`, imported under another name, and both modules' `cube_hook_recommended` are run on the same contexts.
The record is `bitexact_v1.json`: the largest absolute difference per (dataset, mode), which must be exactly 0.0.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network_v2/bitexact_v1.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as C  # noqa: E402

import numpy as np  # noqa: E402

from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

MAIN_COMMIT = "9a561843"


def load_main_module():
    src = subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(C.ROOT), "show", f"{MAIN_COMMIT}:pipeline/isomer_rank/batch_delta_net.py"],
        text=True,
    )
    d = OUT / "track1c_delta_network_v2" / "main_v1_module"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "batch_delta_net_main_v1.py"
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("batch_delta_net_main_v1", f)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["batch_delta_net_main_v1"] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    main_mod = load_main_module()
    captured = C.capture_contexts(C.MODES)
    out = {"main_commit": MAIN_COMMIT, "max_abs_diff": {}, "n_rows": {}, "rows_changed_by_v1": {}}
    worst = 0.0
    for (ds, mode), ctx in sorted(captured.items()):
        hook_ctx = {
            "mode": mode, "mols": ctx["mols"], "mol_arr": ctx["mol_arr"], "tot": ctx["tot"].copy(),
            "lib_sim": None if ctx["lib_sim"] is None else ctx["lib_sim"].copy(), "lib_cut": ctx["lib_cut"],
            "candidates": ctx["candidates"], "molecules": ctx["molecules"], "spec": dict(ctx["spec"]),
        }
        t_branch, _, _ = BDN.cube_hook_recommended(ds, dict(hook_ctx, tot=ctx["tot"].copy()))
        t_main, _, _ = main_mod.cube_hook_recommended(ds, dict(hook_ctx, tot=ctx["tot"].copy()))
        same_nan = bool(np.array_equal(np.isnan(t_branch), np.isnan(t_main)))
        d = float(np.nanmax(np.abs(t_branch - t_main))) if len(t_main) else 0.0
        if not same_nan:
            d = float("inf")
        worst = max(worst, d)
        out["max_abs_diff"][f"{ds}/{mode}"] = d
        out["n_rows"][f"{ds}/{mode}"] = int(len(t_main))
        out["rows_changed_by_v1"][f"{ds}/{mode}"] = int(np.sum(t_main != ctx["tot"]))
        print(f"{ds:28s} {mode:6s} rows={len(t_main):7d} changed_by_v1={out['rows_changed_by_v1'][f'{ds}/{mode}']:6d} max|diff|={d}", flush=True)
    out["worst_max_abs_diff"] = worst
    out["bit_exact"] = bool(worst == 0.0)
    (C.OUT_DIR / "bitexact_v1.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"bit_exact={out['bit_exact']} worst={worst}")


if __name__ == "__main__":
    main()
