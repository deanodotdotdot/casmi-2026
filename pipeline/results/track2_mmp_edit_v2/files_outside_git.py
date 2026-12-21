"""The files outside git of Idea #19: path, size and SHA-256 of every file in this worktree's `build/track2_mmp_edit_v2/`.

Each entry says which step wrote it and whether an open item needs it. Nothing here is installed in the main
checkout's `build/`: the change was not kept. The Stage-2 scores of the 29,159 pairs took a GPU session
(`stage2_scores_all/scores.parquet`, 2.53 compute units by the runner's ledger), so they are listed as the one
input that is costly to make again.

Run: `.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/files_outside_git.py`
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import OUT  # noqa: E402

RES = Path(__file__).resolve().parent
BASE = OUT / "track2_mmp_edit_v2"
STEP = {  # top folder (or file) -> the script that wrote it
    "coconut_mmp_lib_v2.json": "mine_v2_library.py",
    "stage1": "stage1_benchmark.py, stage1_prefilter.py",
    "stage2_candidates": "stage2_candidates.py (the reviewed noref/B table)",
    "stage2_merged": "stage2_merge_plan.py (superseded first plan)",
    "four_cases": "four_cases.py generate/select",
    "score_cache": "four_cases.py select",
    "stage2_candidates_all": "four_cases.py select",
    "stage2_merged_all": "stage2_merge_plan.py build (the Colab inputs)",
    "stage2_scores_all": "colab_batch_score.py --mode colab (the coordinator's session mmp-v2-all)",
    "stage2_scores": "stage2_merge_plan.py verify-split",
    "phase2_cache": "stage2_merge_plan.py verify-split, phase2_cache.py build",
    "phase2": "phase2_driver.py run",
}
COSTLY = {"stage2_scores_all/scores.parquet", "stage2_scores_all/scores.record.json"}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = []
    for p in sorted(x for x in BASE.rglob("*") if x.is_file() and not x.name.endswith(".lock")):
        rel = p.relative_to(BASE).as_posix()
        top = rel.split("/")[0]
        files.append({"path": str(p), "bytes": p.stat().st_size, "sha256": _sha256(p), "written_by": STEP.get(top, "log"),
                      "needs_a_gpu_to_make_again": rel in COSTLY})
    out = {"root": str(BASE), "n_files": len(files), "total_bytes": sum(f["bytes"] for f in files),
           "installed_in_main_build": [], "files": files}
    (RES / "files_outside_git.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(files)} files, {out['total_bytes']:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
