"""Hashes and immutable outputs.

file_sha256 streams a file once and caches the digest by (resolved path, size, mtime) in a JSON file, so the 3 GB
competition train and the other shared inputs are hashed once per change, not once per build. table_digest is a
content digest of a table independent of its parquet encoding: the arrow IPC stream of the table with rows in their
stored order and columns in their stored order. Directories are written through ImmutableDir: a directory whose
manifest exists is complete and is never written again; a directory without one is an unfinished attempt and is
refused too, so a failed build leaves evidence instead of being silently replaced.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def json_digest(obj) -> str:
    return sha256_text(canonical_json(obj))


class HashCache:
    """sha256 of files, cached by (resolved path, size, mtime_ns)."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.data = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text())

    def file(self, path) -> dict:
        p = Path(path).resolve()
        st = p.stat()
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self.data:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
            self.data[key] = h.hexdigest()
            self.save()
        return {"path": str(p), "bytes": st.st_size, "sha256": self.data[key]}

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=0, sort_keys=True))
            os.replace(tmp, self.path)


def table_digest(table: pa.Table) -> str:
    """Content digest of an arrow table (schema metadata dropped, chunking normalised)."""
    table = table.replace_schema_metadata(None).combine_chunks()
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sha256_bytes(sink.getvalue())


def code_digests(paths) -> dict:
    return {str(p): sha256_bytes(Path(p).read_bytes()) for p in sorted(paths)}


def git_state(root: Path) -> dict:
    def run(*args, strip=True):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return (r.stdout.strip() if strip else r.stdout) if r.returncode == 0 else None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": [line[3:] for line in (run("status", "--porcelain", strip=False) or "").splitlines() if line.strip()]}


def runtime() -> dict:
    import numpy
    import pandas
    import rdkit
    return {"python": sys.version.split()[0], "platform": platform.platform(), "rdkit": rdkit.__version__,
            "pyarrow": pa.__version__, "pandas": pandas.__version__, "numpy": numpy.__version__}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ImmutableDir:
    """An output directory written once. Files are written through write_*; seal() writes manifest.json with the
    content digest and sha256 of every file. A sealed directory is complete; an existing unsealed one is refused."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.files = {}

    @staticmethod
    def sealed(path: Path) -> bool:
        return (Path(path) / "manifest.json").exists()

    def open(self):
        if self.path.exists():
            if self.sealed(self.path):
                raise FileExistsError(f"{self.path} is complete; completed artifacts are never overwritten")
            raise FileExistsError(f"{self.path} exists without a manifest (an unfinished attempt); remove it deliberately "
                                  "or build into a new directory")
        self.path.mkdir(parents=True)
        return self

    def _record(self, rel: str, extra: dict):
        p = self.path / rel
        self.files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_bytes(p.read_bytes()), **extra}

    def write_table(self, rel: str, table: pa.Table):
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        table = table.replace_schema_metadata(None)
        pq.write_table(table, p, compression="zstd", write_statistics=True)
        self._record(rel, {"rows": table.num_rows, "content_digest": table_digest(table)})

    def write_frame(self, rel: str, frame):
        self.write_table(rel, pa.Table.from_pandas(frame, preserve_index=False))

    def write_json(self, rel: str, obj):
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
        self._record(rel, {"content_digest": json_digest(obj)})

    def write_text(self, rel: str, text: str):
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        self._record(rel, {"content_digest": sha256_text(text)})

    def seal(self, manifest: dict) -> dict:
        manifest = {**manifest, "files": dict(sorted(self.files.items()))}
        (self.path / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n")
        return manifest


def content_digests(directory: Path) -> dict:
    """{relative file: content digest} from a sealed directory's manifest (what a rebuild must reproduce)."""
    m = json.loads((Path(directory) / "manifest.json").read_text())
    return {k: v.get("content_digest") for k, v in m["files"].items()}
