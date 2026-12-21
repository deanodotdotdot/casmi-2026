"""Idea #22: list the files outside git that Phase 2 needs (path, size, SHA-256), in `build_files.json` beside this.

They live in this checkout's `build/track2_formula_rescue/`: the cached rescue pools of `phase1_stage1_bench.py`
(`phase1/<dataset>/pool_<condition>_<mode>.parquet`), the Stage-2 score caches of `phase1_score_local.py`
(`score_cache/<dataset>_rescue_stage2_scores.parquet`), and Phase 2's new files (`phase2/local_score/`: the scored
candidates, spectra slice and scores of `colab_batch_score.py --mode local`; `phase2/score_cache/`: the rescue gen
files, the extended Stage-2 tables and the cache manifest). Reads nothing else.

  .venv/bin/python -I pipeline/results/track2_formula_rescue/build_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT

BASE = OUT / "track2_formula_rescue"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    files = (sorted(BASE.glob("phase1/*/pool_*.parquet")) + sorted(BASE.glob("score_cache/*.parquet"))
             # Phase 2: the scored new pairs, and the files of this experiment's own cache that are not copies of
             # the installed Reach v2 cache (the copies keep the installed SHA-256 values).
             + sorted((BASE / "phase2" / "local_score").glob("*.parquet"))
             + sorted((BASE / "phase2" / "local_score" / "out").glob("scores.*"))
             + sorted((BASE / "phase2" / "score_cache").glob("*_wide_rescue_gen_v1.json"))
             + sorted((BASE / "phase2" / "score_cache").glob("*_stage2_scores.parquet"))
             + [BASE / "phase2" / "score_cache" / "score_cache_manifest.json"])
    files = [p for p in files if p.is_file()]
    rows = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]
    out = {"root": "the worktree of branch exp-w5-formula-rescue", "files": rows,
           "total_bytes": sum(r["bytes"] for r in rows)}
    dest = Path(__file__).resolve().parent / "build_files.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(rows)} files, {out['total_bytes']:,} bytes -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
