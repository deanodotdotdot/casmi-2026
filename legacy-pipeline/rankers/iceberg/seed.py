"""The caches of this branch's end-to-end runs (the skew check, the S1-unchanged check), seeded so that nothing outside
build/rankers/iceberg/ is written (rankers/scope.py's `seed` pattern): the scope's fragment parts and GLACIER's
simulation parts (build/rankers/scope/fragments/, build/rankers/scope/sim_cache/: the snapshot S1's pre-push skew check
read, 225 parts) hard-linked into build/rankers/iceberg/fragments/ and glacier_sim_cache/ (parts are written once and never
changed, so a link is a snapshot; new parts go only here), and the scope's benchmark key cache copied (its writer
rewrites the file whole). The record: results/rankers/iceberg/caches.json.

  .venv/bin/python -I rankers/iceberg/seed.py
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump, git_commit  # noqa: E402

MINE = BUILD / "iceberg"
FRAGMENTS, GLACIER_CACHE, KEY_CACHE = MINE / "fragments", MINE / "glacier_sim_cache", MINE / "benchmark_key_cache.parquet"
SRC_FRAGMENTS, SRC_GLACIER, SRC_KEYS = BUILD / "scope" / "fragments", BUILD / "scope" / "sim_cache", BUILD / "scope" / "benchmark_key_cache.parquet"


def main() -> None:
    from rankers.scope import link_parts
    doc = {"git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for name, src, dst in (("fragments", SRC_FRAGMENTS, FRAGMENTS), ("glacier_sim_cache", SRC_GLACIER, GLACIER_CACHE)):
        doc[name] = {"source": str(src.relative_to(BUILD.parent.parent)), **link_parts(src, dst), "parts": len(list(dst.glob("part-*.parquet")))}
    if not KEY_CACHE.exists():
        shutil.copy2(SRC_KEYS, KEY_CACHE)
    doc["key_cache"] = {"source": str(SRC_KEYS.relative_to(BUILD.parent.parent)), "copy": str(KEY_CACHE.relative_to(BUILD.parent.parent)),
                        "bytes": KEY_CACHE.stat().st_size}
    dump(doc, RESULTS / "iceberg" / "caches.json")
    print(doc)


if __name__ == "__main__":
    main()
