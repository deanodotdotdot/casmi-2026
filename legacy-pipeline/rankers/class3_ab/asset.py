"""The ISDB references as the Kaggle dataset mass-spec-isdbref (predict/class3/isdb.py reads it), from
rankers/class3_isdbref/references.py's table (build/isdbref/isdb_refs.parquet and isdb_fp.npy: `references.py parse keys
build`, untrusted MGFs parsed, never executed):

  isdbref_rows.parquet   one row per (metric key, polarity), the table's row order: metric_key, polarity (+1 [M+H]+,
                         -1 [M-H]-), ik14 (the record's own InChIKey first block), precursor_mz, mz, intensity (float64
                         lists, as the table holds them)
  isdbref_keys.parquet   one row per metric key: its representative record's SMILES and packed Morgan fingerprint (the
                         record with the smallest InChIKey over both polarities: the table's key_smiles and key_row)
  isdbref_manifest.json  sizes and sha256 of the two files, the source table's (never `manifest.json`: the kernel
                         finds the pipeline dataset as the only manifest.json under /kaggle/input)
  dataset-metadata.json  slug mass-spec-isdbref (created private: `kaggle datasets create` without --public)

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_ab/asset.py
"""
from __future__ import annotations

MANIFEST_FILE = "isdbref_manifest.json"  # not manifest.json, which names the pipeline dataset in the kernel

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402

from rankers.class3_ab import BUILD, ROOT  # noqa: E402

SRC = ROOT / "build" / "isdbref"
OUT = BUILD / "kaggle_dataset"
OWNER = "deanodotdotdot"  # the team's Kaggle account (the other datasets' ids)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from predict.class3.isdb import KEYS_FILE, ROWS_FILE, SLUG
    from rankers.common import git_commit
    t = pq.read_table(SRC / "isdb_refs.parquet")
    fp = np.load(SRC / "isdb_fp.npy")
    if fp.shape != (t.num_rows, 256):
        raise SystemExit("the fingerprints do not match the references")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pa.table({"metric_key": t.column("metric_key"), "polarity": t.column("polarity"), "ik14": t.column("ik14"),
                     "precursor_mz": t.column("precursor_mz"), "mz": t.column("mz"), "intensity": t.column("intensity")})
    pq.write_table(rows, OUT / ROWS_FILE, compression="zstd", compression_level=9)
    d = t.select(["row", "metric_key", "inchikey", "smiles"]).to_pandas()
    first = d.sort_values(["metric_key", "inchikey"], kind="stable").drop_duplicates("metric_key", keep="first")
    keys = pa.table({"metric_key": pa.array(first["metric_key"].tolist(), pa.string()), "smiles": pa.array(first["smiles"].tolist(), pa.string()),
                     "fp": pa.array([fp[r].tobytes() for r in first["row"]], pa.binary(256))})
    pq.write_table(keys, OUT / KEYS_FILE, compression="zstd", compression_level=9)
    files = {n: {"bytes": (OUT / n).stat().st_size, "sha256": sha256(OUT / n)} for n in (ROWS_FILE, KEYS_FILE)}
    manifest = {"built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(), "slug": SLUG,
                "source": "data/isdb/isdb_lotus_{pos,neg}_energySum.mgf (ISDB 5.0.0, Zenodo 14887271, CC BY 4.0) through rankers/class3_isdbref/references.py",
                "source_table_sha256": {"isdb_refs.parquet": sha256(SRC / "isdb_refs.parquet"), "isdb_fp.npy": sha256(SRC / "isdb_fp.npy")},
                "rows": t.num_rows, "metric_keys": keys.num_rows, "peaks": int(pc.sum(pc.list_value_length(t.column("mz"))).as_py()),
                "files": files, "total_bytes": sum(f["bytes"] for f in files.values())}
    (OUT / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + "\n")
    (OUT / "dataset-metadata.json").write_text(json.dumps({"title": SLUG, "id": f"{OWNER}/{SLUG}", "licenses": [{"name": "CC-BY-4.0"}]}, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
