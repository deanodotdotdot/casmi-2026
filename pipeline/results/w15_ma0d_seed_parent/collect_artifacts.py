"""Record the completed experiment's own build artifacts for read-only review."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.paths import OUT


def main():
    dest = Path(__file__).resolve().parent
    # Completion is required so that hashes cannot describe a partially written run.
    execution = json.loads((dest / "fixed_arm_execution.json").read_text())
    assert all(execution["arms"][a]["exit_code"] == 0 for a in ("same", "cross"))
    assert (dest / "nested_oof_report.json").is_file()
    assert json.loads((dest / "all_adduct_availability.json").read_text())["complete"]
    assert json.loads((dest / "audit_parent_identity.json").read_text())["final_caches_complete"]
    base = OUT / "w15_ma0d_seed_parent"
    paths = sorted(p for p in base.rglob("*") if p.is_file())
    artifacts = []
    for path in paths:
        # Every traversed path is beneath this experiment's private output root.
        path.resolve().relative_to(base.resolve())
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        artifacts.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha))
    receipt = dict(root=str(base), files=len(artifacts), bytes=sum(a["bytes"] for a in artifacts),
        artifacts=artifacts, scope="private experiment outputs only; no input/evaluation files read")
    (dest / "artifact_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Recorded {len(artifacts)} private output artifacts ({receipt['bytes']} bytes)", flush=True)


if __name__ == "__main__":
    main()
