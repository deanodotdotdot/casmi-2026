"""Small, single-process equality checks and timings against a trusted local git revision.

Run from an isolated checkout, e.g. python -I scripts/benchmark_scorer_hotspots.py --baseline 566ec3c.
Defaults to synthetic inputs; --sample-root also reads a small subset of completed b75 tier-2 tables.
Never writes a pipeline table, model, library, or simulation cache. Times exclude imports, compilation
and structure preparation. The JSON goes to stdout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from predict.scorers import Context, MoleculeInput, analogue as A, frag2 as F  # noqa: E402


def reference(revision, name, directory):
    source = subprocess.check_output(["git", "show", f"{revision}:predict/scorers/{name}.py"], cwd=ROOT)
    path = Path(directory) / f"{name}_before.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(f"{name}_before", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compare(before, after, repeat):
    expected, actual = before(), after()  # also warms the JIT before measuring
    np.testing.assert_array_equal(actual, expected)
    samples = [[], []]
    for i in range(repeat):
        for k in ((0, 1) if i % 2 == 0 else (1, 0)):
            start = time.perf_counter()
            (before, after)[k]()
            samples[k].append(time.perf_counter() - start)
    old, new = (statistics.median(v) for v in samples)
    return {"exact_equal": True, "values": int(actual.size), "before_ms": old * 1000,
            "after_ms": new * 1000, "speedup": old / new, "repeats": repeat}


def real_frag2_sample(root, old_f, limit):
    """Read a small subset of completed b75 tier-2 tables; no labels, scoring readouts or writes to the source tree."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    root = Path(root)
    tag = "t2_top300_b75"
    fold_file = root / f"build/rankers/frag2/scores_{tag}_fold0.parquet"
    ids = []
    for batch in pq.ParquetFile(fold_file).iter_batches(columns=["molecule_id"], batch_size=8192, use_threads=False):
        ids = list(dict.fromkeys(ids + batch.column(0).to_pylist()))[:limit]
        if len(ids) >= limit:
            break
    filters = [("molecule_id", "in", ids)]
    table = pq.read_table(root / f"build/merge/rerank_{tag}.parquet", filters=filters,
                          columns=["condition", "molecule_id", "candidate_key", "position"], use_threads=False).to_pandas()
    table = table.sort_values(["condition", "molecule_id", "position"], kind="stable")
    rows = pq.read_table(root / "build/benchmark/tier2_queries.parquet", filters=filters,
                         columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"], use_threads=False).to_pandas()
    rows = dict(tuple(rows.groupby("molecule_id", sort=False)))
    keys = sorted(set(table["candidate_key"]))
    smiles = {}
    for path in (root / "build/rankers/_common/key_smiles.parquet", root / f"build/rankers/b75/key_smiles_{tag}.parquet"):
        key_column = next(c for c in pq.read_schema(path).names if c != "smiles")
        part = pq.read_table(path, filters=[(key_column, "in", keys)], columns=[key_column, "smiles"], use_threads=False).to_pydict()
        smiles.update(zip(part[key_column], part["smiles"]))
    conditions = []
    for cond, sub in table.groupby("condition", sort=False):
        molecules = [MoleculeInput(mid, rows[mid], g["candidate_key"].tolist(), [smiles[k] for k in g["candidate_key"]])
                     for mid, g in sub.groupby("molecule_id", sort=False)]
        conditions.append((cond, molecules))
    old_f._loss_llr = F._loss_llr
    old_sc, new_sc = old_f.Frag2Scorer(), F.Frag2Scorer()
    for sc in (old_sc, new_sc):
        sc.ensure(list(smiles.values()), processes=1, log=lambda s: None)

    def score_conditions(sc, extra):
        start = time.perf_counter()
        parts = []
        for cond, molecules in conditions:
            ctx = Context("benchmark", processes=1, log=lambda s: None, key=(2, cond), extra=extra)
            scores = sc.score(molecules, ctx)
            parts.extend(scores[m.molecule_id] for m in molecules)
        return np.vstack(parts), time.perf_counter() - start

    reports = {}
    for label, extra, score_file in (("full_losses", {}, root / f"build/rankers/frag2/scores_{tag}.parquet"),
                                    ("fold0_losses", {F.LOSS_OVERRIDE: str(root / "build/rankers/hygiene/frag2_losses_fold0.json")}, fold_file)):
        before, before_s = score_conditions(old_sc, extra)
        after, after_s = score_conditions(new_sc, extra)
        np.testing.assert_array_equal(after, before)
        saved = pq.read_table(score_file, filters=filters, columns=["condition", "molecule_id", "candidate_key", *F.COLUMNS], use_threads=False).to_pandas()
        saved = table.merge(saved, on=["condition", "molecule_id", "candidate_key"], how="left", validate="one_to_one", sort=False)
        np.testing.assert_array_equal(after.astype(np.float32), saved[list(F.COLUMNS)].to_numpy(np.float32))
        reports[label] = {"exact_equal_float64": True, "exact_equal_saved_float32": True, "values": int(after.size),
                          "before_seconds": before_s, "after_seconds": after_s, "speedup": before_s / after_s}
    return {"source_root": str(root), "molecules": len(ids), "groups": sum(len(ms) for _, ms in conditions),
            "cache_hits": new_sc.cache_hits, "cached_matrix_bytes": new_sc.features_cache_bytes, "checks": reports}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="a trusted local git revision before the optimization")
    ap.add_argument("--repeat", type=int, default=21)
    ap.add_argument("--sample-root", type=Path, help="optional read-only source checkout with completed b75 tier-2 tables")
    ap.add_argument("--sample-molecules", type=int, default=16)
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be positive")
    if args.sample_molecules < 1:
        ap.error("--sample-molecules must be positive")
    rng = np.random.default_rng(17)
    a = rng.integers(0, 256, (300, A.N_FP_BYTES), dtype=np.uint8)
    b = rng.integers(0, 256, (100, A.N_FP_BYTES), dtype=np.uint8)
    a[0], b[0] = 0, 0
    with tempfile.TemporaryDirectory(prefix="scorer-reference-") as tmp:
        old_a, old_f = (reference(args.baseline, name, tmp) for name in ("analogue", "frag2"))
        doc = {"baseline": args.baseline, "note": "synthetic microbenchmarks; concurrent jobs affect timings",
               "tanimoto_300x100": compare(lambda: old_a.tanimoto(a, b), lambda: A.tanimoto(a, b), args.repeat)}
        molecule = MoleculeInput("query", None, [f"c{i}" for i in range(len(a))], [f"s{i}" for i in range(len(a))])
        relatives = {f"a{i}": (0.9 - i * 0.005, 0.8 - i * 0.004, 0.9 - i * 0.005, float(i)) for i in range(len(b))}
        scorers = [old_a.AnalogueScorer(), A.AnalogueScorer()]
        for sc in scorers:
            sc.cand_fp = dict(zip(molecule.smiles, a))
            sc.structures = SimpleNamespace(row={k: i for i, k in enumerate(relatives)}, fp=b)
        doc["analogue_features_300x100"] = compare(lambda: scorers[0].features(molecule, relatives),
                                                   lambda: scorers[1].features(molecule, relatives), args.repeat)
        smiles = ["CCCCO", "CCC(C)O", "CC(C)CO", "CCOCC", "CCCCN", "invalid",
                  "COc1cc(ccc1O)C=CC(=O)O", "OCC1OC(Oc2ccccc2)C(O)C(O)C1O"]
        structures = [F.structure(smiles[i % len(smiles)]) for i in range(300)]
        spectra = [F.spectrum_of([31.018, 41.039, 45.034, 56.062, 77.039, 95.049], [0.4, 1.0, 0.3, 0.6, 0.5, 0.7], 257.1, adduct)
                   for adduct in ("[M+H]+", "[M+Na]+", "[M-H]-")]
        losses = F._loss_llr()
        doc["frag2_features_300x3"] = compare(lambda: old_f.molecule_features(structures, spectra, losses),
                                              lambda: F.molecule_features(structures, spectra, losses), args.repeat)
        import pandas as pd
        measured = pd.DataFrame({"ms2_mzs": [[31.018, 41.039, 45.034, 56.062, 77.039, 95.049]] * 3,
                                 "ms2_normalized_intensities": [[0.4, 1.0, 0.3, 0.6, 0.5, 0.7]] * 3,
                                 "precursor_mz": [257.1] * 3, "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-"]})
        m = MoleculeInput("query", measured, [f"c{i}" for i in range(300)], [smiles[i % len(smiles)] for i in range(300)])
        ctx = Context("benchmark", processes=1, log=lambda s: None)
        before_sc, after_sc = old_f.Frag2Scorer(), F.Frag2Scorer()
        old_f._loss_llr = lambda path=None: losses
        doc["frag2_repeated_score_300x3"] = compare(lambda: before_sc.score([m], ctx)["query"],
                                                   lambda: after_sc.score([m], ctx)["query"], args.repeat)
        if args.sample_root:
            doc["frag2_real_sample"] = real_frag2_sample(args.sample_root, old_f, args.sample_molecules)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
