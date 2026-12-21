"""Build a clean self-contained code tarball for Colab A100 training & scoring."""
from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INCLUDE_FILES = (
    "pipeline/__init__.py",
    "pipeline/model_health.py",
    "pipeline/fiora_timstof/__init__.py",
    "pipeline/fiora_timstof/LICENSE-FIORA.txt",
    "pipeline/fiora_timstof/chemistry.py",
    "pipeline/fiora_timstof/model.py",
    "pipeline/fiora_timstof/scoring.py",
    "pipeline/fiora_timstof/train.py",
    "pipeline/fiora_timstof/eval_gpu.py",
)


def make_code_tarball(out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in INCLUDE_FILES:
            src = ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required file for Colab bundle: {src}")
            tf.add(src, arcname=rel)
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes, sha256={h[:16]}...)")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    make_code_tarball(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
