"""Manifest of the files outside git that Reach v3 (#15) wrote: path, size, SHA-256.

Covers `build/track2_reach_v2/` (Stage-1 pools, flat pool tables, Stage-2 scores once ingested, the Stage-1
screens, the Colab plan) and `build/track2_reach_v3_placement/production_specialist_json/`. Smoke runs, logs, lock
files, the Colab client's working files (`out/colab/`) and the coordinator's `launcher.log` are left out. Writes `build/track2_reach_v2/files_manifest.json` and a copy beside this script.

    .venv/bin/python -I pipeline/results/track2_reach_v3_placement/write_files_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.paths import OUT  # noqa: E402

ROOTS = (OUT / "track2_reach_v2", OUT / "track2_reach_v3_placement" / "production_specialist_json")
SKIP_SUFFIXES = (".lock", ".log", ".tmp")
RECORD_DIR = Path(__file__).resolve().parent


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    files = []
    for root in ROOTS:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.suffix in SKIP_SUFFIXES or p.name == "files_manifest.json":
                continue
            if "colab" in p.relative_to(root).parts[:-1] or p.name == "launcher.log":
                continue  # the Colab client's working files and the coordinator's launcher log, not inputs
            files.append({"path": str(p.relative_to(OUT.parent)), "bytes": p.stat().st_size, "sha256": _sha256(p)})
    man = {
        "schema": "track2_reach_v3_placement/files_manifest/v1",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": "paths are relative to the checkout that holds build/ (this worktree until the install)",
        "n_files": len(files),
        "total_bytes": int(sum(f["bytes"] for f in files)),
        "files": files,
    }
    text = json.dumps(man, indent=1) + "\n"
    (OUT / "track2_reach_v2" / "files_manifest.json").write_text(text, encoding="utf-8")
    (RECORD_DIR / "files_manifest.json").write_text(text, encoding="utf-8")
    print(f"{len(files)} files, {man['total_bytes']:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
