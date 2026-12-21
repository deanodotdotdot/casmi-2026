"""Write the Colab plan before the GNPS timsTOF stress twins pass has its MMP and glyco pools (coordinator's request).

Runs the reviewed `build_reach_pool.run_plan` unchanged (commit 991469ee). The only difference: for the three pool
files that the GNPS twins pass has not written yet (`mmp`, `mmp_live`, `glyco_live`), and only while they do not
exist, `run_plan` reads an empty pool instead of stopping. Any other missing pool file still stops the run. The
pairs those three pools add are scored later on CPU (`colab_batch_score.py --mode local`) as a top-up, and
`run_phase2_eval.py ingest` fails closed if any pooled (molecule, key) pair is left without a score.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/plan_partial.py --shards 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

PENDING: frozenset[tuple[str, str, str]] = frozenset(
    ("gnps_timstof_stress", "twins", p) for p in ("mmp", "mmp_live", "glyco_live")
)


def _load_brp():
    spec = importlib.util.spec_from_file_location("build_reach_pool", HERE / "build_reach_pool.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shards", type=int, default=4)
    args = ap.parse_args(argv)
    brp = _load_brp()
    empty = OUT / "track2_reach_v3_placement" / "plan_partial" / "empty_gen.json"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_text(json.dumps({"mA": {}, "mB": {}}), encoding="utf-8")
    real_gen_path = brp.gen_path
    substituted: list[str] = []

    def gen_path(ds: str, mode: str, pool: str) -> Path:
        p = real_gen_path(ds, mode, pool)
        if (ds, mode, pool) in PENDING and not p.is_file():
            if p.name not in substituted:
                substituted.append(p.name)
            return empty
        return p

    brp.gen_path = gen_path
    summary = brp.run_plan(int(args.shards), list(brp.POOL_FILES))
    summary["status"] = "REVIEWED_PASS_991469ee" if not substituted else "REVIEWED_PASS_991469ee_PARTIAL"
    summary["pending_pool_files"] = substituted
    summary["pending_note"] = (
        "These pool files did not exist when the plan was written; their pairs are scored on CPU as a top-up."
        if substituted else "All pool files existed."
    )
    DC._atomic_write_json(brp.PLAN_DIR / "plan_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("status", "total_unique_pairs", "pairs_by_dataset", "shard_loads", "pending_pool_files")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
