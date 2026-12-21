"""Gather the private build records of the experiment's jobs into one committed file,
results/rankers/class3_simfeat/jobs.json: the radius structures and deep dump (build/radius/), this package's analogue
dump, the candidate tables (build/simfeat/), the simulations (simulate.json), with the GLACIER cache's part count.

  .venv/bin/python -I rankers/class3_simfeat/jobs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rankers.class3_simfeat import BUILD, RESULTS, ROOT  # noqa: E402

RECORDS = {
    "radius_structures": ROOT / "build" / "radius" / "structures.json",
    "radius_deep_dump": ROOT / "build" / "radius" / "dump.json",
    "analogue_dump": BUILD / "dump.json",
    "tables_t1_exact_r07": BUILD / "t1radius" / "tables.json",
    "tables_t2_class3": BUILD / "cands_t2_class3.json",
    "tables_t1_class1": BUILD / "cands_t1_class1.json",
    "simulate": BUILD / "simulate.json",
}


def main() -> None:
    out = {k: json.loads(p.read_text()) if p.exists() else None for k, p in RECORDS.items()}
    cache = BUILD / "sim_cache"
    out["sim_cache_parts"] = len(list(cache.glob("part-*.parquet"))) if cache.is_dir() else 0
    out["sources"] = {k: str(p.relative_to(ROOT)) for k, p in RECORDS.items()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "jobs.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {RESULTS / 'jobs.json'}")


if __name__ == "__main__":
    main()
