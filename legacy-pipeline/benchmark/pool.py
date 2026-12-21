"""The candidate pool: COCONUT 2.0 plus every molecule of the cleaned table, one row per metric key with a
representative SMILES, exact mass and heavy-atom composition (build/benchmark/pool.parquet). Also seeds the
scorer's key cache with the pool's keys, so scoring guesses drawn from the pool costs nothing.

Run: .venv/bin/python -I benchmark/pool.py [--processes N]   (about ten minutes: COCONUT's 739k structures)
"""
from __future__ import annotations

import os
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD, COMBINED  # noqa: E402
from benchmark.scorer import KEY_CACHE  # noqa: E402
from clean.chem import normalize_many  # noqa: E402
from clean.lookup import coconut_structures  # noqa: E402

POOL = BUILD / "pool.parquet"


def composition(smiles: str) -> str:
    from rdkit import Chem
    counts = Counter(a.GetSymbol() for a in Chem.MolFromSmiles(smiles).GetAtoms() if a.GetAtomicNum() > 1)
    return "".join(f"{el}{counts[el]}" for el in sorted(counts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    lib = pq.read_table(COMBINED, columns=["molecule_key", "normalized_smiles"]).to_pandas().drop_duplicates("molecule_key")
    coco = coconut_structures()
    print(f"library molecules {len(lib):,}; COCONUT structures {len(coco):,}; normalising COCONUT", file=sys.stderr, flush=True)
    chem = normalize_many(list(coco.values()), args.processes)
    rows = [{"molecule_key": c["molecule_key"], "inchikey14": c["inchikey14"], "smiles": c["normalized_smiles"], "exact_mass": c["exact_mass"], "source": "coconut"}
            for c in chem.values() if c is not None]
    lib_chem = normalize_many(lib.normalized_smiles.tolist(), args.processes)
    rows += [{"molecule_key": c["molecule_key"], "inchikey14": c["inchikey14"], "smiles": c["normalized_smiles"], "exact_mass": c["exact_mass"], "source": "library"}
             for c in lib_chem.values() if c is not None]
    pool = pd.DataFrame(rows).sort_values(["molecule_key", "source"]).drop_duplicates("molecule_key")  # 'coconut' sorts before 'library'
    pool["composition"] = [composition(s) for s in pool.smiles]
    pool["in_coconut"] = pool.inchikey14.isin(coco)
    BUILD.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(POOL, index=False)
    # seed the scorer's cache: the pool's SMILES are single-fragment and stereo-free, so their metric key is molecule_key
    cache = pd.read_parquet(KEY_CACHE) if KEY_CACHE.exists() else pd.DataFrame(columns=["smiles", "key", "composition"])
    seed = pool[["smiles", "molecule_key", "composition"]].rename(columns={"molecule_key": "key"})
    pd.concat([cache, seed]).drop_duplicates("smiles").to_parquet(KEY_CACHE, index=False)
    print(f"pool: {len(pool):,} molecules ({pool.source.value_counts().to_dict()}), in COCONUT {int(pool.in_coconut.sum()):,}; key cache {len(seed):,} entries")


if __name__ == "__main__":
    main()
