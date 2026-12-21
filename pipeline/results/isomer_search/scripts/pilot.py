"""Step 2 of the enumerate-and-score experiment, the mechanism pilot (pipeline/docs/enumerate-and-score.md, section 11
and its registration of 16 November 2026): run as research with no runtime limit, on the user's decision, and read once.

  setsid nohup /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/pilot.py run > build/isomer_search/pilot_run.log 2>&1 &
  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/pilot.py read --record pipeline/results/isomer_search/pilot.json

`run` (restart-safe: an output whose record matches is read, not run again; a search through isomer_search.stage's own
check, an adapter when it ranked these candidates with these proposals, the other stages when their record exists):
  panel      the first 256 identity groups of Public natural products in folds 0 and 1 by the SHA-256 of
             [20261114, component_id] (Step 1's order), each group's primary case, the unsupported queries included
  chain      spectra, formula, formula_rank, formula_to_isomer from their three-spectrum queries; the two hide files;
             the answer-hidden view; the baseline ranking (ranker-glacier) of each condition
  per setting (depth 1, then depth 3 at width 2): the search and the ranking adapter (research: every admitted candidate
             simulated) in the ordinary condition (ledger of hashes), the answer-hidden condition (ledger with SMILES)
             and the random-seed control in the answer-hidden condition (section 10.1)
Outputs go to build/isomer_search/pilot/ of the checkout that holds this script; the shared inputs are read from the
main checkout's build/. `run` reads no answer except through the judge-side preparation of the answer-hidden view and
its hide file.

`read` is the one reading: pipeline/evaluation/search_reader.py over every run, per setting (module docstring of the
record it writes, pilot.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))  # run as a script under `python -I`
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import step1 as S1  # noqa: E402  the panel order, the hide files, the inputs and the reuse checks are Step 1's

N = 256
OUT = S1.OWN / "pilot"
SETTINGS = (("d1", 1, 2), ("d3", 3, 2))  # the registered two (16 November 2026), the submission's first
CONDITIONS = (("ordinary", "guide", "hashes"), ("hidden", "guide", "smiles"), ("control", "hash", "smiles"))  # (name, seeding, ledger)
log = S1.log


def run(out: Path = OUT, processes: int | None = None, torch_threads: int = 4) -> dict:
    from pipeline.evaluation import catalog
    from pipeline.evaluation import hidden_view as HV
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.formula_to_isomer.index import KEYS_FILE
    from pipeline.isomer_rank import generated
    from pipeline.isomer_rank import stage as rank_stage
    from pipeline.isomer_search import search as S
    from pipeline.isomer_search import stage as search_stage
    from pipeline.spectra import stage as spectra_step
    import pyarrow.compute as pc
    t0 = time.time()
    processes = processes or len(os.sched_getaffinity(0))
    out.mkdir(parents=True, exist_ok=True)
    pan = S1.panel(N)
    cases = [p["case_id"] for p in pan]
    if (out / "panel.txt").exists() and (out / "panel.txt").read_text().split() != cases:
        raise ValueError(f"{out} holds another panel")
    (out / "panel.txt").write_text("\n".join(cases) + "\n")
    if not (out / "queries.parquet").exists():
        q = pq.read_table(catalog.query_path(S1.DATASET, root=S1.EVALUATION))
        q = q.filter(pc.is_in(q.column("molecule_id"), value_set=pa.array(cases, q.schema.field("molecule_id").type)))
        pq.write_table(q, out / "queries.parquet")
    o, h = out / "ordinary", out / "hidden"
    if not S1._done(o / "spectra", "spectra"):
        spectra_step.run(out / "queries.parquet", o / "spectra", "raw", log=log)
    if not S1._done(o / "formula", "formula"):
        formula.run(o / "spectra", o / "formula", processes=processes, log=log)
    if not S1._done(o / "formula_rank", "formula_rank"):
        formula_rank.run(o / "formula", o / "spectra", o / "formula_rank", restrict_to=S1.INDEX / KEYS_FILE, processes=processes, log=log)
    if not S1._done(o / "formula_to_isomer", "formula_to_isomer"):
        formula_to_isomer.run(o / "formula_rank", o / "formula_to_isomer", index=S1.INDEX, log=log)
    hide_t, hide_n = out / "hide_twins.parquet", out / "hide_noref.parquet"
    S1.twins_hide(cases, hide_t)
    HV.reference_hide(S1.DATASET, hide_n, cases, root=S1.EVALUATION, library=S1.LIBRARY)
    kw = S1.ranking_kwargs(out / "glacier_cache")
    if not S1._done(h / "formula_to_isomer", "hidden view"):
        HV.build(o / "formula_rank", h / "formula_to_isomer", HV.hidden_keys(S1.DATASET, S1.EVALUATION, cases), index=S1.INDEX, log=log)
    for cdir, base, hide in ((o / "formula_to_isomer", o / "isomer_rank", hide_t), (h / "formula_to_isomer", h / "isomer_rank", hide_n)):
        if not S1._done(base, "baseline ranking"):
            rank_stage.run(cdir, o / "spectra", base, reference=S1.REFERENCE, hide=hide, log=log, threads=processes, processes=processes, **kw)
    runs = {}
    for name, depth, width in SETTINGS:
        for cond, seeding, ledger in CONDITIONS:
            cdir = o / "formula_to_isomer" if cond == "ordinary" else h / "formula_to_isomer"
            hide = hide_t if cond == "ordinary" else hide_n
            sdir = out / name / cond / "isomer_search"
            adir = out / name / cond / "isomer_rank_ens"
            t1 = time.time()
            srec = search_stage.run(cdir, o / "spectra", sdir, mist=S1.MIST, config=S.Config(depth=depth, width=width, seeding=seeding), processes=processes,
                                    torch_threads=torch_threads, ledger=ledger, log=log, reuse=True)
            if not S1._adapter_matches(adir, cdir, sdir):
                generated.run(cdir, sdir, o / "spectra", adir, reference=S1.REFERENCE, hide=hide, log=log, threads=processes, processes=processes,
                              simulate="admitted", **kw)
            runs[f"{name}/{cond}"] = {"search": str(sdir), "adapter": str(adir), "status": srec["status"], "molecules_by_status": srec["counts"]["molecules_by_status"],
                                      "seconds": round(time.time() - t1, 1), "session": srec.get("session")}
            log(f"pilot: {name}/{cond} done ({runs[f'{name}/{cond}']['molecules_by_status']})")
    manifest = {"panel": pan, "runs": runs, "seconds": round(time.time() - t0, 1), "processes": processes, "torch_threads": torch_threads}
    (out / "run.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    log(f"pilot: every run done in {manifest['seconds']} s")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["run", "read"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--record", default=str(HERE.parent / "pilot.json"))
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()
    if a.command == "run":
        run(Path(a.out), a.processes)
    else:
        from pilot_read import read  # noqa: E402  the reading, kept apart from the runs
        read(Path(a.out), Path(a.record))


if __name__ == "__main__":
    main()
