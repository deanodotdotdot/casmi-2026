"""Build the compact reference-spectrum metadata file ref_meta.npz for F7-AnaCross production scoring.

`retrieval.RefSpectra` needs, per reference spectrum, the enveda-180 flag and the collision-energy features (kind,
value, known) to pick each relative's representative spectrum. They come from the cleaned table
(`clean/combined.parquet`, about 2 GB), which the offline Kaggle notebook does not have. This script reads the table
once and writes the four per-spectrum arrays, in the reference file's order, to one .npz (allow_pickle=False):

  is_e180 (bool), ce_kind (int8), ce_val (float32), ce_known (bool)   one entry per reference spectrum
  n_ref (int64, [1])                                                  the reference's spectrum count
  obs_keys_sha256 (str, [1])                                          SHA-256 of the reference's observation keys
  format (str, [1])                                                   retrieval.REF_META_FORMAT

`RefSpectra(ref, ref_meta_npz=PATH)` checks the count and the SHA-256 against the opened reference and aligns the
arrays onto a reference that carries extra spectra (`extra_reference_parquet`): the extra spectra get is_e180=False and
ce_known=False.

    .venv/bin/python -I pipeline/orth_anacross/build_ref_meta.py [--reference DIR] [--combined PARQUET] [--out NPZ]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.orth_anacross import retrieval as R  # noqa: E402

DEFAULT_OUT = R.OUT / "orth_anacross" / R.REF_META_NAME


def ref_meta_arrays(ref, meta) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The arrays of ref_meta.npz for reference `ref` from the cleaned table's metadata frame `meta`."""
    arrs, matched = R.spectrum_meta_from_frame(ref, meta)
    sha = R.observation_keys_sha256(np.asarray(ref.spectrum_observation_key))
    out = {**arrs, "n_ref": np.array([int(ref.n)], np.int64), "obs_keys_sha256": np.array([sha]),
           "format": np.array([R.REF_META_FORMAT])}
    info = {"n_ref": int(ref.n), "table_rows": int(len(meta)), "rows_matched": matched,
            "is_e180": int(arrs["is_e180"].sum()), "ce_known": int(arrs["ce_known"].sum()), "obs_keys_sha256": sha}
    return out, info


def write_ref_meta(path: str | Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    for k in arrays:  # read back without pickle: every array must be plain numeric / fixed-width text
        with open(tmp, "rb") as fh:
            np.load(fh, allow_pickle=False)[k]
    tmp.replace(path)
    return path


def build(reference_dir: str | Path, combined: str | Path, out: str | Path, log=print) -> dict[str, Any]:
    import hashlib

    t0 = time.time()
    man = R.Manifest(allowed_roots=[Path(reference_dir), Path(combined)])
    ref = R.open_reference(man, reference_dir)
    meta = R.read_reference_meta(man, combined)
    arrays, info = ref_meta_arrays(ref, meta)
    p = write_ref_meta(out, arrays)
    info.update({"out": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                 "reference_dir": str(reference_dir), "combined": str(combined), "seconds": round(time.time() - t0, 1),
                 "opened_path_manifest": man.to_json()})
    p.with_suffix(".json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    log(f"wrote {p} ({info['bytes'] / 2**20:.1f} MiB, {info['n_ref']:,} spectra, {info['is_e180']:,} enveda-180, "
        f"{info['ce_known']:,} with a known collision energy) in {info['seconds']} s")
    return info


def main(argv: Sequence[str] | None = None) -> int:
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.paths import INPUTS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, default=REFERENCE_DIR)
    ap.add_argument("--combined", type=Path, default=INPUTS / R.COMBINED_TABLE_NAME)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    build(a.reference, a.combined, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
