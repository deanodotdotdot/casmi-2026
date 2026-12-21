"""The 3D features of the dev04 cube's candidates (exp-w5-conformer-bde). CPU only; no model; no CASMI file.

Which rows get features (fixed before any read of the model; README, "The decision rule"): every shortlist row
(`in_shortlist`) of every development molecule of the cube (folds 0 to 4; `external_check` rows keep the cube's value).
Production would do the same: the features of the shortlist's candidates (the first 100), after the shortlist is fixed.
A row outside the shortlist keeps B's cosine.

Writes this worktree's build/track3_conformer_bde/cube_features/ (shards, then features.npy, index.parquet,
meta.json) and pipeline/results/track3_conformer_bde/cube_features.json (the counts, the status shares, the timing and
the SHA-256 of the two data files).

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/cube_features.py --processes 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import conformer_bde as C  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT, lock  # noqa: E402

EXP = "track3_conformer_bde"
RESULTS = ROOT / "pipeline" / "results" / EXP
OUT_DIR = OUT / EXP / "cube_features"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cube_rows(cube: Path = DEV04_CUBE) -> pd.DataFrame:
    """The rows that get features: shortlist rows of the development molecules (folds 0 to 4)."""
    man = json.loads((cube / "manifest.json").read_text())
    DC.assert_no_casmi(man["datasets"])
    mols = pq.read_table(cube / "molecules.parquet", columns=["molecule_id", "dataset", "fold"]).to_pandas()
    base = pq.read_table(cube / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"]).to_pandas()
    fold = base.merge(mols[["dataset", "molecule_id", "fold"]], on=["dataset", "molecule_id"], how="left")["fold"].astype(str).to_numpy()
    base["fold"] = fold
    base["row"] = np.arange(len(base), dtype=np.int64)
    return base[(base.fold != "external_check") & base.in_shortlist.astype(bool)].copy()


def load(out_dir: Path = OUT_DIR) -> tuple[pd.DataFrame, np.ndarray]:
    """(index: smiles, status, seconds; features (n, N_FEATURES) float32) as written by main."""
    meta = json.loads((out_dir / "meta.json").read_text())
    if meta["feature_spec_sha256"] != C.feature_spec_digest():
        raise RuntimeError(f"{out_dir}: features of another definition")
    idx = pq.read_table(out_dir / "index.parquet").to_pandas()
    x = np.load(out_dir / "features.npy", allow_pickle=False)
    if len(idx) != len(x):
        raise RuntimeError(f"{out_dir}: index and features differ in length")
    return idx, x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--limit", type=int, default=0, help="first N distinct SMILES only (a smoke run)")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with lock(out):
        rows = cube_rows()
        smiles = sorted(set(rows.smiles.astype(str)))
        if a.limit:
            smiles = smiles[:a.limit]
        log(f"cube: {len(rows):,} shortlist rows of the development molecules, {len(smiles):,} distinct SMILES; {a.processes} processes")
        r = C.featurize_to_store(smiles, out / "shards", processes=a.processes, shard=10_000, log=log, nice_increment=0)
        idx = pd.DataFrame({"smiles": smiles, "status": r["status"].astype(np.int8), "seconds": r["seconds"].astype(np.float32)})
        pq.write_table(pa.Table.from_pandas(idx, preserve_index=False), out / "index.parquet")
        np.save(out / "features.npy", r["x"].astype(np.float32), allow_pickle=False)
        sec = r["seconds"].astype(np.float64)
        meta = {"experiment": "exp-w5-conformer-bde", "what": "3D features of the dev04 cube's shortlist candidates, folds 0 to 4",
                "feature_version": C.FEATURE_VERSION, "feature_spec_sha256": C.feature_spec_digest(), "n_features": C.N_FEATURES,
                "rows": int(len(rows)), "molecules": int(rows.molecule_id.nunique()), "distinct_smiles": int(len(smiles)),
                "status": C.status_counts(r["status"]), "features_used_share": round(float(C.features_ok(r["status"]).mean()), 5),
                "rows_with_features_share": round(float(C.features_ok(idx.set_index("smiles").status.reindex(rows.smiles.astype(str)).to_numpy()).mean()), 5),
                "seconds_per_molecule": {"median": round(float(np.median(sec)), 4), "p95": round(float(np.percentile(sec, 95)), 4),
                                         "max": round(float(sec.max()), 3), "mean": round(float(sec.mean()), 4), "sum_cpu_s": round(float(sec.sum()), 1)},
                "processes": a.processes, "wall_s": round(time.time() - t0, 1), "limit": a.limit or None,
                "files": {n: {"bytes": (out / n).stat().st_size, "sha256": C.sha256_file(out / n)} for n in ("features.npy", "index.parquet")},
                "casmi_files_read": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        if not a.limit:
            (RESULTS / "cube_features.json").write_text(json.dumps({**meta, "path": str(out)}, indent=1) + "\n")
        log(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
