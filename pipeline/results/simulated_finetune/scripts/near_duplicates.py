"""The pairs of same-formula simulated molecules whose simulated spectra are nearly the same, for the trainer's isomer
batches (pipeline/docs/isomer-synthetic-data.md): within a batch neither is counted as the other's negative.

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/near_duplicates.py \
      [--table build/simulated_finetune/simulated_v2.parquet] [--out build/simulated_finetune/simulated_v2_near_duplicates.parquet]

Each molecule's 35 eV training row (variant "35": the peaks the model reads), its intensities summed into 0.01 Da bins,
square-rooted and scaled to unit length; the cosine of every pair of molecules of one formula (the molecule table's
formula_key); the pairs above 0.9 written as (key_a, key_b, cosine). GLACIER places a fragment at its formula's exact
mass, so the same fragment of two isomers falls in the same bin. Records
pipeline/results/simulated_finetune/near_duplicates.json (--record).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy import sparse  # noqa: E402

THRESHOLD, BIN, VARIANT = 0.9, 0.01, "35"
RESULTS = ROOT / "pipeline" / "results" / "simulated_finetune"


def unit_rows(mzs: list, its: list) -> sparse.csr_matrix:
    """One row per spectrum: intensities summed into BIN-wide bins, square-rooted, scaled to unit length."""
    lengths = np.array([len(m) for m in mzs], np.int64)
    r = np.repeat(np.arange(len(mzs)), lengths)
    c = np.rint(np.concatenate(mzs).astype(np.float64) / BIN).astype(np.int64) if lengths.sum() else np.zeros(0, np.int64)
    v = np.concatenate(its).astype(np.float64) if lengths.sum() else np.zeros(0)
    x = sparse.coo_matrix((v, (r, c)), shape=(len(mzs), int(c.max(initial=0)) + 1)).tocsr()
    x.sum_duplicates()
    x.data = np.sqrt(np.clip(x.data, 0, None))
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norm[norm == 0] = 1.0
    return sparse.diags(1.0 / norm) @ x


def pairs_within(groups: np.ndarray, x: sparse.csr_matrix, threshold: float = THRESHOLD):
    """(i, j, cosine) of the rows i < j of one group (rows sorted by group) whose cosine exceeds `threshold`; and the
    number of pairs read."""
    starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    ends = np.r_[starts[1:], len(groups)]
    out_i, out_j, out_c, n_pairs = [], [], [], 0
    for s, e in zip(starts, ends):
        n = e - s
        if n < 2:
            continue
        n_pairs += n * (n - 1) // 2
        g = x[s:e]
        sim = (g @ g.T).toarray()
        i, j = np.nonzero(np.triu(sim > threshold, 1))
        out_i.append(i + s), out_j.append(j + s), out_c.append(sim[i, j])
    cat = lambda v, t: np.concatenate(v).astype(t) if v else np.zeros(0, t)  # noqa: E731
    return cat(out_i, np.int64), cat(out_j, np.int64), cat(out_c, np.float64), n_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default=str(ROOT / "build" / "simulated_finetune" / "simulated_v2.parquet"))
    ap.add_argument("--out", default=None, help="default: <table stem>_near_duplicates.parquet beside it")
    ap.add_argument("--record", default=str(RESULTS / "near_duplicates.json"))
    a = ap.parse_args()
    t0 = time.time()
    table = Path(a.table)
    out = Path(a.out) if a.out else table.with_name(table.stem + "_near_duplicates.parquet")
    mols = pq.read_table(table.with_name(table.stem + "_molecules.parquet"), columns=["molecule_key", "formula_key", "source"]).to_pandas()
    rows = pq.read_table(table, columns=["molecule_key", "ms2_mzs", "ms2_normalized_intensities", "variant"], filters=[("variant", "=", VARIANT)])
    rows = rows.to_pydict()
    print(f"{len(rows['molecule_key']):,} rows at {VARIANT} eV, {len(mols):,} molecules ({time.time() - t0:.0f} s)", flush=True)
    m = mols.set_index("molecule_key")
    of = dict(zip(mols.molecule_key, mols.formula_key.astype(np.uint64)))  # a dict, not a reindex: a missing key would turn the 64-bit keys to floats
    fk = np.array([of.get(k, 0) for k in rows["molecule_key"]], np.uint64)
    keep = fk > 0
    order = np.flatnonzero(keep)[np.argsort(fk[keep], kind="stable")]
    keys = np.array(rows["molecule_key"], object)[order]
    if len(set(keys.tolist())) != len(keys):
        raise SystemExit(f"a molecule has two {VARIANT} eV rows")
    x = unit_rows([rows["ms2_mzs"][k] for k in order], [rows["ms2_normalized_intensities"][k] for k in order])
    i, j, c, n_pairs = pairs_within(fk[order], x)
    src = m.source.reindex(keys).to_numpy()
    kinds = np.where(src[i] == src[j], np.where(src[i] == "pubchem_only", "pubchem_only_both", "annotated_both"), "one_of_each")
    pq.write_table(pa.table({"key_a": pa.array(keys[i].tolist(), pa.string()), "key_b": pa.array(keys[j].tolist(), pa.string()),
                             "cosine": pa.array(c, pa.float32())}), out, compression="zstd")
    sizes = np.bincount(np.unique(fk[order], return_inverse=True)[1])
    doc = {"what": "pairs of same-formula simulated molecules whose 35 eV training spectra have a cosine above 0.9 (0.01 Da bins, square-rooted)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "table": str(table), "threshold": THRESHOLD, "bin_da": BIN, "variant": VARIANT,
           "molecules_with_a_row": int(len(order)), "formulas": int(len(sizes)), "formulas_of_two_or_more": int((sizes >= 2).sum()),
           "pairs_read": int(n_pairs), "pairs_above_threshold": int(len(i)), "share_above_threshold": round(len(i) / max(n_pairs, 1), 4),
           "by_kind": {k: int((kinds == k).sum()) for k in ("annotated_both", "one_of_each", "pubchem_only_both")},
           "molecules_in_a_pair": int(len(set(i.tolist()) | set(j.tolist()))), "file": str(out), "seconds": round(time.time() - t0, 1)}
    Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    Path(a.record).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
