"""The GNPS multiplex synthesis libraries' structures (data/gnps_multiplex/, untrusted: parsed with clean.readers only),
keyed by the scorer's metric key and the plain InChIKey first block (rankers.class3pool.probe.key_one, the class-3 pool
probe's own keying), written to build/class3_absent/multiplex_structures.parquet (one row per distinct structure string:
kind, value, metric_key, block, exact_mass, formula, charge, entries) and a record beside it.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec .venv/bin/python -I benchmark/class3_absent/multiplex.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd  # noqa: E402

from benchmark.class3_absent.common import BUILD, MULTIPLEX_DIR, log, sha256_file, write_json  # noqa: E402

FILES = [f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}" for i in (1, 2, 3, 4)]
OUT = BUILD / "multiplex_structures.parquet"


def parse_file(path: str) -> pd.DataFrame:
    """One MGF's entries: (file, index, smiles, inchi, inchikey, name), by clean.readers' iter_mgf and mgf_fields."""
    from clean.readers import iter_mgf, mgf_fields, read_text
    rows = []
    for i, (meta, _peaks) in enumerate(iter_mgf(read_text(Path(path)))):
        f = mgf_fields(meta)
        rows.append({"file": Path(path).stem, "index": i, "smiles": f["smiles"], "inchi": f["inchi"], "inchikey": f["inchikey"], "name": f["name"]})
    return pd.DataFrame(rows)


def key_one(item):
    from rankers.class3pool.probe import key_one as probe_key_one
    return probe_key_one(item)


def nearest(threads: int) -> None:
    """Each census molecule's nearest multiplex structure (common.max_tanimoto over the distinct multiplex metric keys'
    stereo-free Morgan fingerprints, the molecule's own metric key excluded): build/class3_absent/nn_multiplex.parquet."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from benchmark.class3_absent.common import as_words, destereo_mol, max_tanimoto, packed_fp
    t0 = time.time()
    mx = pd.read_parquet(OUT, columns=["smiles", "metric_key"]).dropna().drop_duplicates("metric_key")
    fps, keys = [], []
    for s, k in zip(mx["smiles"], mx["metric_key"]):
        f = packed_fp(destereo_mol(s))
        if f is not None:
            fps.append(f)
            keys.append(k)
    W = as_words(np.stack(fps))
    pop = np.bitwise_count(W).sum(axis=1, dtype=np.int32)
    keys = np.array(keys)
    u = pd.read_parquet(BUILD / "census.parquet", columns=["molecule_key", "smiles"])

    def one(i):
        f = packed_fp(destereo_mol(u["smiles"].iat[i]))
        if f is None:
            return np.nan, None
        t, j = max_tanimoto(as_words(f[None, :])[0], W, pop, keys == u["molecule_key"].iat[i])
        return t, (keys[j] if j >= 0 else None)

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, range(len(u))))
    out = pd.DataFrame({"molecule_key": u["molecule_key"], "nn_multiplex": [r[0] for r in res], "nn_multiplex_key": [r[1] for r in res]})
    out.to_parquet(BUILD / "nn_multiplex.parquet", index=False)
    log(f"nearest multiplex structure for {len(out):,} molecules over {len(keys):,} multiplex keys ({time.time() - t0:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--nearest", action="store_true", help="only the census molecules' nearest multiplex structure (after census.py)")
    args = ap.parse_args()
    if args.nearest:
        nearest(args.processes)
        return
    t0 = time.time()
    paths = [MULTIPLEX_DIR / f"{n}.mgf" for n in FILES]
    with get_context("spawn").Pool(min(args.processes, len(paths))) as pool:
        entries = pd.concat(pool.map(parse_file, [str(p) for p in paths]), ignore_index=True)
    log(f"parsed {len(entries):,} entries ({time.time() - t0:.0f} s)")
    kind = entries["smiles"].notna().map({True: "smiles", False: "inchi"})
    kind[entries["smiles"].isna() & entries["inchi"].isna()] = None
    entries["kind"] = kind
    entries["value"] = entries["smiles"].where(entries["smiles"].notna(), entries["inchi"])
    todo = sorted({(k, v) for k, v in zip(entries["kind"], entries["value"]) if k is not None})
    log(f"{len(todo):,} distinct structure strings to key on {args.processes} processes")
    with get_context("spawn").Pool(args.processes) as pool:
        keyed = pd.DataFrame(pool.map(key_one, todo, chunksize=200))
    n_entries = entries.groupby(["kind", "value"]).size().rename("entries").reset_index()
    keyed = keyed.merge(n_entries, on=["kind", "value"], how="left")
    BUILD.mkdir(parents=True, exist_ok=True)
    keyed.to_parquet(OUT, index=False)
    api = {e["name"]: e["spectra_count"] for e in json.loads((MULTIPLEX_DIR / "gnps2_libraries.json").read_text())}
    rec = {"files": {n: {"entries": int((entries["file"] == n).sum()), "api_spectra_count": api.get(n), "sha256": sha256_file(MULTIPLEX_DIR / f"{n}.mgf")} for n in FILES},
           "entries": int(len(entries)), "entries_without_structure": int(entries["kind"].isna().sum()), "distinct_strings": len(todo),
           "strings_unparsed": int(keyed["smiles"].isna().sum()), "metric_keys": int(keyed["metric_key"].nunique()), "blocks": int(keyed["block"].nunique()),
           "reader": "clean.readers.iter_mgf + mgf_fields; keyed by rankers.class3pool.probe.key_one (benchmark.scorer.key_and_composition)",
           "seconds": round(time.time() - t0, 1)}
    write_json(OUT.with_suffix(".json"), rec, overwrite=True)
    log(json.dumps({k: v for k, v in rec.items() if k != "files"}))


if __name__ == "__main__":
    main()
