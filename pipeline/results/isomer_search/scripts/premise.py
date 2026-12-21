"""The skeleton-key premise of pipeline/docs/enumerate-and-score.md, section 7, tested on real structures before the
search relies on it: RDKit's tautomer canonicalization (the competition identity's: pipeline/evaluation/
organizer_identity.py) never changes which heavy atoms are bonded. Per structure, the skeleton key
(pipeline/isomer_search/edits.py, skeleton_key) of the parsed, stereo-free input and of its canonical tautomer must be
equal. The sample: random rows of the isomer index and of the isomer stage's candidates for Public natural products and
GNPS timsTOF stress (the evaluation runs' formula_to_isomer outputs; no answer is read).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/premise.py --record pipeline/results/isomer_search/premise.json \
      [--n-index 60000] [--n-public 30000] [--n-gnps 20000] [--processes 32]

It was first run on 15 November 2026 with a skeleton key written out the same way, before edits.py existed (0 of
110,000 differed), and is run again here with edits.skeleton_key itself. Standard InChI keeps every bond between the
index's ten elements (it disconnects metals only), so with the premise two different skeleton keys mean two different
competition identities.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402


def work(chunk):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from pipeline.isomer_search.edits import skeleton_key
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    out = []
    for s in chunk:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            out.append((s, "unparsed", None, None, 0.0))
            continue
        Chem.RemoveStereochemistry(m)
        t = time.perf_counter()
        try:
            c = te.Canonicalize(m)
        except Exception as e:  # noqa: BLE001
            out.append((s, f"raised:{type(e).__name__}", None, None, 0.0))
            continue
        dt = time.perf_counter() - t
        k0, k1 = skeleton_key(m), skeleton_key(c)
        out.append((s, "ok" if k0 == k1 else "DIFFERENT", k0, k1, dt))
    return out


def sample_parquet(path, n, seed):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    total = f.metadata.num_rows
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(total, size=min(n, total), replace=False))
    out, a = [], 0
    for g in range(f.metadata.num_row_groups):
        b = a + f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(rows, [a, b])
        if hi > lo:
            col = f.read_row_group(g, columns=["smiles"]).column("smiles").to_pylist()
            out += [col[r - a] for r in rows[lo:hi]]
        a = b
    return out


def sample_index(path, n, seed):
    import pyarrow as pa
    with pa.memory_map(str(path)) as src:
        r = pa.ipc.open_file(src)
        nb = r.num_record_batches
        rng = np.random.default_rng(seed)
        out = []
        per = max(1, -(-n // min(4000, nb)))
        for b in sorted(rng.choice(nb, size=min(4000, nb), replace=False)):
            batch = r.get_batch(int(b))
            col = batch.column(batch.schema.get_field_index("smiles"))
            pick = rng.choice(len(col), size=min(per, len(col)), replace=False)
            out += [col[int(i)].as_py() for i in pick]
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--index", default="/home/dean/mass-spec/build/formula_to_isomer/index/index.arrow")
    ap.add_argument("--runs", default="/home/dean/mass-spec/build/evaluation_runs")
    ap.add_argument("--n-index", type=int, default=60000)
    ap.add_argument("--n-public", type=int, default=30000)
    ap.add_argument("--n-gnps", type=int, default=20000)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    t0 = time.time()
    sets = {
        "index": sample_index(a.index, a.n_index, 20261115),
        "public_natural_products_candidates": sample_parquet(f"{a.runs}/public_natural_products/up_to_3_spectra/formula_to_isomer/candidates.parquet", a.n_public, 1),
        "gnps_timstof_stress_candidates": sample_parquet(f"{a.runs}/gnps_timstof_stress/up_to_3_spectra/formula_to_isomer/candidates.parquet", a.n_gnps, 2),
    }
    print({k: len(v) for k, v in sets.items()}, f"sampled in {time.time() - t0:.0f} s", flush=True)
    report = {"rule": " ".join(__doc__.split("\n\n")[0].split()), "sets": {}, "samples": {"index_seed": 20261115, "public_seed": 1, "gnps_seed": 2}}
    with get_context("spawn").Pool(a.processes) as pool:
        for name, smiles in sets.items():
            chunks = [smiles[i:i + 200] for i in range(0, len(smiles), 200)]
            res = [r for part in pool.imap(work, chunks) for r in part]
            status = {}
            for r in res:
                status[r[1].split(":")[0]] = status.get(r[1].split(":")[0], 0) + 1
            diff = [r for r in res if r[1] == "DIFFERENT"]
            changed_by_canon = None
            times = np.array([r[4] for r in res if r[1] in ("ok", "DIFFERENT")])
            report["sets"][name] = {"structures": len(res), "by_status": status, "different_examples": [r[:4] for r in diff[:20]],
                                    "canonicalize_ms": {"median": round(1e3 * float(np.median(times)), 2), "p95": round(1e3 * float(np.quantile(times, 0.95)), 2),
                                                        "max": round(1e3 * float(times.max()), 1)} if len(times) else None}
            print(name, json.dumps(report["sets"][name])[:600], flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    report["rdkit"] = __import__("rdkit").__version__
    Path(a.record).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
