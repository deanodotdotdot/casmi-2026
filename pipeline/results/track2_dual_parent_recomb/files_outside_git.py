"""List the files outside git that this experiment wrote (path, size, SHA-256) into `files_outside_git.json`.

Covers this worktree's `build/track2_dual_parent_recomb/` (Phase 0 search and audit, Phase 1 generation and pre-filter
scores, Stage-2 candidates and scores, the Phase 2 cache and ranked dirs). Shard logs and ranked dirs are listed by
folder total only; every other file one by one.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

RES = Path(__file__).resolve().parent
WT = RES.parents[2]
ROOT = WT / "build" / "track2_dual_parent_recomb"
BY_FOLDER = ("phase2/eval_k6",)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = []
    folders = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(WT).as_posix()
        top = next((f for f in BY_FOLDER if rel.startswith(f"build/track2_dual_parent_recomb/{f}/")), None)
        if top is not None:
            d = folders.setdefault(top, {"files": 0, "bytes": 0})
            d["files"] += 1
            d["bytes"] += p.stat().st_size
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": _sha256(p)})
    out = {"worktree": str(WT), "n_files": len(files), "total_bytes": sum(f["bytes"] for f in files),
           "folders_by_total": folders, "files": files}
    (RES / "files_outside_git.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
