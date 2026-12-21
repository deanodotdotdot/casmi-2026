"""The tier-C tables (results/rankers/tierc/README.md, "The table"), from the class-3 pool probe's keyed structures
(build/rankers/class3pool/structures_filtered_pool.parquet, rankers/class3pool/probe.py at b8838d1: one row per metric
key of the FILTERED partitions, with its representative SMILES, RDKit exact mass and pool membership).

  serving    build/rankers/tierc/kaggle_dataset/tierc.parquet: the structures in the test's range (157 to 1,159 Da) in no
             pool row (by metric key or InChIKey first block): 72,256 rows, what the kernel reads (dataset mass-spec-tierc)
  benchmark  build/rankers/tierc/tierc_benchmark.parquet: the serving rows plus the structures in range in neither
             PubChem nor COCONUT whose pool row is a library-only tier-A row (1,204), each with `pool_key` naming that row:
             the benchmark's class 3 hides the library rows of its molecules, so their tier-C twins must exist there

Both have the pool's schema (pool/build.py: molecule_key = the metric key, smiles, exact_mass, tier "C", cid -1, the
counts 0, every flag False) plus `pool_key` (null in the serving table), one row per metric key, sorted by exact mass
then key. predict.merge.TierC reads them; a row whose pool_key is a pool row the run may propose drops (tier A wins), so
outside the benchmark's class 3 the two tables serve the same rows. The manifest (tierc_manifest.json beside the serving
table, and results/rankers/tierc/table.json) records the counts, the sizes and the md5s.

  .venv/bin/python -I rankers/tierc/build_table.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from rankers.tierc import BENCHMARK, BUILD, DATASET, MANIFEST, PROBE, RESULTS, ROOT, SERVING  # noqa: E402

MASS_LO, MASS_HI = 157.0, 1159.0  # the hidden test's range (README.md), as the probe counted it
FLAGS = ["in_coconut", "in_library", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb", "kegg",
         "lipidmaps", "metabolights", "metabolomics_workbench"]  # build/pool/pool.parquet's flag columns, in its order


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    return c + ("-dirty" if dirty else "")


def rows_of(s: pd.DataFrame) -> pd.DataFrame:
    """The selected structures as tier-C rows: the selection of the module docstring, the pool's columns plus pool_key."""
    return pd.DataFrame({"molecule_key": s["metric_key"].astype(str).to_numpy(), "smiles": s["smiles"].astype(str).to_numpy(),
                         "exact_mass": s["exact_mass"].astype(np.float64).to_numpy(), "pool_key": s["pool_key"].to_numpy(object)})


def table(df: pd.DataFrame) -> pa.Table:
    """The pool's schema (pool/build.py's assemble) plus pool_key, sorted by exact mass then key."""
    df = df.sort_values(["exact_mass", "molecule_key"], kind="stable").reset_index(drop=True)
    n = len(df)
    cols = {"molecule_key": pa.array(df["molecule_key"].tolist(), pa.large_string()), "smiles": pa.array(df["smiles"].tolist(), pa.large_string()),
            "exact_mass": pa.array(df["exact_mass"].to_numpy(np.float64), pa.float64()), "tier": pa.array(["C"] * n, pa.string()),
            "cid": pa.array(np.full(n, -1, np.int64)), "pmid_count": pa.array(np.zeros(n, np.int32)), "patent_count": pa.array(np.zeros(n, np.int32)),
            "n_taxa": pa.array(np.zeros(n, np.int32))}
    for f in FLAGS:
        cols[f] = pa.array(np.zeros(n, bool))
    cols["pool_key"] = pa.array([None if (k is None or (isinstance(k, float) and np.isnan(k))) else str(k) for k in df["pool_key"]], pa.string())
    return pa.table(cols)


def write(t: pa.Table, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path, compression="zstd")
    mass = t.column("exact_mass").to_numpy()
    assert np.all(np.diff(mass) >= 0), "not sorted by mass"
    assert pc.count_distinct(t.column("molecule_key")).as_py() == t.num_rows, "a metric key twice"
    return {"path": str(path.relative_to(ROOT)), "rows": t.num_rows, "bytes": path.stat().st_size, "md5": md5(path),
            "mass_min": round(float(mass.min()), 4), "mass_max": round(float(mass.max()), 4),
            "with_pool_key": int(t.num_rows - t.column("pool_key").null_count)}


def main() -> None:
    t0 = time.time()
    s = pd.read_parquet(PROBE)
    s["in_range"] = (s["exact_mass"] >= MASS_LO) & (s["exact_mass"] <= MASS_HI)
    assert s["metric_key"].is_unique
    r = s[s["in_range"]]
    serving = r[r["pool_tier"].isna()]
    neither = r[~r["pool_in_pubchem"].astype(bool) & (r["pool_in_coconut"] != True)]  # noqa: E712  (the probe's "in neither PubChem nor COCONUT")
    twins = neither[neither["pool_tier"].notna()]
    assert set(serving["metric_key"]) <= set(neither["metric_key"]), "a serving row in PubChem or COCONUT"
    assert (twins["pool_tier"] == "A").all() and (twins["pool_in_library"] == True).all(), "a twin that is not a library tier-A row"  # noqa: E712
    serving_rows = rows_of(serving).assign(pool_key=None)
    bench_rows = pd.concat([serving_rows, rows_of(twins)], ignore_index=True)
    rec = {"source": {"path": str(PROBE.relative_to(ROOT)), "md5": md5(PROBE), "rows": int(len(s)),
                      "written_by": "rankers/class3pool/probe.py --set filtered at b8838d1 (results/rankers/class3pool/counts_filtered.json)"},
           "selection": {"structures (metric keys)": int(len(s)), "in range 157 to 1,159 Da": int(len(r)),
                         "in range, no pool row (serving)": int(len(serving)), "in range, in neither PubChem nor COCONUT": int(len(neither)),
                         "of which a library-only tier-A row (the benchmark's twins)": int(len(twins)),
                         "twins whose pool_key is their metric key": int((twins["pool_key"] == twins["metric_key"]).sum())},
           "charge": {"serving": {str(k): int(v) for k, v in serving["charge"].value_counts().sort_index().items()}},
           "smiles_bytes_serving": int(serving["smiles"].str.len().sum())}
    rec["serving"] = write(table(serving_rows), SERVING)
    rec["benchmark"] = write(table(bench_rows), BENCHMARK)
    rec["git_commit"] = git_commit()
    rec["seconds"] = round(time.time() - t0, 1)
    rec["built"] = time.strftime("%Y-%m-%d %H:%M:%S")
    DATASET.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"table": "tierc.parquet", **rec["serving"], "source": rec["source"], "selection": rec["selection"],
                                    "git_commit": rec["git_commit"], "built": rec["built"]}, indent=1) + "\n")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "table.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
