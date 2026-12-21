"""The stage with the set ranker-glacier-fragments-analogues-mist on one evaluation dataset, library off, on the inputs of
the default set's reading (pubchem-only-share), against the harness (mist_term.py) at the chosen variant and w: the
answer's place of every molecule, and the order of each molecule's first 100 (17 November 2026).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_stage_check.py DATASET [--processes N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import REFERENCE_DIR, stage  # noqa: E402
from pipeline.results.isomer_rank.scripts import mist_term as T  # noqa: E402
from pipeline.results.isomer_rank.scripts.mist_term_capture import STORES  # noqa: E402
from pipeline.results.isomer_rank.scripts.mist_term_features import CHECKPOINT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--processes", type=int, default=1)
    a = ap.parse_args()
    ds = a.dataset
    run = T.TREE / ds / T.VIEW
    rec_old = json.loads((run / f"isomer_rank_{T.BASE}_nolib" / "record.json").read_text())
    out = T.WORK / "stage_check" / ds
    t0 = time.time()
    rec = stage.run(run / "formula_to_isomer", rec_old["input"]["spectra"], out, reference=None, hide=None, weights=T.SET, cosines=rec_old["input"]["cosines"],
                    threads=1, processes=a.processes, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                    simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, mist=CHECKPOINT, log=lambda s: print(f"[{ds}] {s}", flush=True))
    secs = time.time() - t0
    r = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    ch = json.loads(T.RECORD.read_text())["chosen"]
    d, mols, _ = T.load(ds)
    from pipeline.evaluation import catalog
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    differ, orders_differ, n = 0, 0, 0
    for m in mols:
        if not isinstance(m, T.Molecule):
            continue
        n += 1
        new = m.score + ch["w"] * m.term(ch["variant"])
        mine = m.places(new)["nolib"]
        g = r[r.molecule_id == m.id]
        hit = g[g.key.isin(acc.get(m.id, set()))]
        theirs = float(hit["rank"].min()) if len(hit) else np.nan
        if not ((np.isnan(theirs) and (np.isnan(mine) or mine > 100)) or theirs == mine):
            differ += 1
        idx = np.arange(m.n)
        order = sorted(idx, key=lambda i: (-new[i], i))[:len(g)]
        if list(np.asarray(g.key)) != list(m.keys[order]):
            orders_differ += 1
    res = {"dataset": ds, "molecules": n, "answer_places_that_differ": differ, "first_100_orders_that_differ": orders_differ,
           "stage_seconds": round(secs, 1), "mist": {k: v for k, v in rec["config"]["mist"].items() if k != "rule"}}
    (out / "check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
