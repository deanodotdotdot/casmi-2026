"""Write the corpus-level SHA-256 manifest of Track Y2: `build/w16b_y2_glacier_vnp_corpus/MANIFEST.json`, with a
copy as `corpus_MANIFEST.json` next to this script. It lists every deliverable file (the structure table, the parent
links, the spectra files and the spectra manifest) with rows, bytes and SHA-256, and the verdicts of the leak audit
and the spectra check that cover them.

  .venv/bin/python -I pipeline/results/w16b_y2_glacier_vnp_corpus/write_corpus_manifest.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C

HERE = Path(__file__).resolve().parent
FILES = ["structures_1m.parquet", "edges.parquet", "known_edges.parquet"]


def main() -> int:
    work = C.WORK
    paths = [work / f for f in FILES] + sorted((work / "spectra").glob("spectra_*.parquet")) + [work / "spectra" / "MANIFEST.json"]
    files = {}
    for p in paths:
        rec = {"bytes": p.stat().st_size, "sha256": C.sha256_file(p)}
        if p.suffix == ".parquet":
            rec["rows"] = pq.ParquetFile(p).metadata.num_rows
        files[str(p.relative_to(work))] = rec
    audit = json.loads((HERE / "leak_audit.json").read_text())
    verify = json.loads((HERE / "spectra_verify.json").read_text())
    if verify["files"] != {k.split("/", 1)[1]: {**v, "matches_manifest": True} for k, v in files.items()
                           if k.startswith("spectra/spectra_")}:
        raise ValueError("spectra files changed since spectra_verify.json")
    if verify["structures_sha256"] != files["structures_1m.parquet"]["sha256"]:
        raise ValueError("structure table changed since spectra_verify.json")
    head = subprocess.run(["git", "-C", str(_ROOT), "--no-optional-locks", "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    info = {
        "schema_version": "glacier_vnp_corpus_manifest/v1",
        "corpus": "Track Y2: GLACIER v2 synthetic timsTOF spectra of 1,050,000 biosynthetic derivatives of COCONUT natural products",
        "root": str(work), "code_commit_at_write": head,
        "n_molecules": files["structures_1m.parquet"]["rows"],
        "spectra_rows_per_polarity": {p: sum(v["rows"] for k, v in files.items() if k.startswith(f"spectra/spectra_{p}_"))
                                      for p in ("pos", "neg")},
        "models": {"pos": {"path": str(C.POS_CKPT), "sha256": C.POS_CKPT_SHA256, "adduct": "[M+H]+"},
                   "neg": {"path": str(C.NEG_CKPT), "sha256": C.NEG_CKPT_SHA256, "adduct": "[M-H]-"}},
        "leak_audit": {"verdict": audit.get("verdict"), "record": "pipeline/results/w16b_y2_glacier_vnp_corpus/leak_audit.json"},
        "spectra_check": {"verdict": verify["verdict"], "cpu_parity": verify["cpu_parity"]["verdict"],
                          "record": "pipeline/results/w16b_y2_glacier_vnp_corpus/spectra_verify.json"},
        "files": files,
    }
    for out in (work / "MANIFEST.json", HERE / "corpus_MANIFEST.json"):
        C.atomic_write_json(out, info)
    print(json.dumps({k: info[k] for k in ("n_molecules", "spectra_rows_per_polarity", "leak_audit", "spectra_check")}, indent=2))
    print(len(files), "files,", sum(v["bytes"] for v in files.values()), "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
