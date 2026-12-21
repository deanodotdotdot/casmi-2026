"""Every guess a submission would write, checked with RDKit: does each SMILES parse, is its competition key (computed
here from the SMILES, pipeline.formula_to_isomer.structures.competition_key) the key the ranking stage wrote beside it,
and are the keys distinct within a molecule? Read for a submission.csv and for the first 25 rows of each molecule of
the given ranking-stage outputs (contract ranked/v1). The stage needs no RDKit; this is the offline check of what it
wrote.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/check_guesses.py --submission build/submission/submission.csv \
        --ranked build/submission/isomer_rank build/formula_to_isomer/tier1/isomer_rank_nolib ... [--processes 28]

Writes pipeline/results/isomer_rank/guesses_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import RESULTS  # noqa: E402

MAX_GUESSES = 25


def keys_of(smiles: list[str]) -> list[tuple[bool, str | None]]:
    from rdkit import Chem, RDLogger
    from pipeline.formula_to_isomer.structures import competition_key
    RDLogger.DisableLog("rdApp.*")
    return [(Chem.MolFromSmiles(s) is not None, competition_key(s)) for s in smiles]


def compute(smiles: set[str], processes: int) -> dict:
    todo = sorted(smiles)
    chunks = [todo[i:i + 2000] for i in range(0, len(todo), 2000)]
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
        got = [x for part in ex.map(keys_of, chunks) for x in part]
    return dict(zip(todo, got))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--submission", nargs="*", default=[])
    ap.add_argument("--ranked", nargs="*", default=[])
    ap.add_argument("--processes", type=int, default=28)
    a = ap.parse_args()
    t0 = time.time()
    lists = {}  # name -> DataFrame(molecule_id, smiles, key or None)
    for path in a.submission:
        s = pd.read_csv(path)
        rows = [(m, g, None) for m, cell in zip(s.molecule_id, s.smiles) for g in str(cell).split(";")]
        lists[str(path)] = pd.DataFrame(rows, columns=["molecule_id", "smiles", "key"])
    for path in a.ranked:
        r = pq.read_table(Path(path) / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles"]).to_pandas()
        lists[str(path)] = r[r["rank"] <= MAX_GUESSES][["molecule_id", "smiles", "key"]]
    smiles = set().union(*(set(d.smiles) for d in lists.values()))
    print(f"{len(smiles):,} distinct SMILES in {len(lists)} lists", flush=True)
    known = compute(smiles, a.processes)
    out = {"what": "every guess parsed with RDKit, its competition key computed from the SMILES", "rdkit": None, "lists": {}}
    from rdkit import rdBase
    out["rdkit"] = rdBase.rdkitVersion
    for name, d in lists.items():
        parsed = d.smiles.map(lambda s: known[s][0])
        ck = d.smiles.map(lambda s: known[s][1])
        dup = pd.DataFrame({"m": d.molecule_id, "k": ck}).duplicated().sum()
        stored = d.key.notna()
        out["lists"][name] = {"molecules": int(d.molecule_id.nunique()), "guesses": int(len(d)), "not_parsing": int((~parsed).sum()),
                              "without_a_key": int(ck.isna().sum()), "keys_repeated_within_a_molecule": int(dup),
                              "stored_key_differs_from_computed": int((stored & (d.key != ck)).sum()) if stored.any() else None,
                              "guesses_per_molecule_max": int(d.groupby("molecule_id").size().max())}
        print(name, out["lists"][name], flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "guesses_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
