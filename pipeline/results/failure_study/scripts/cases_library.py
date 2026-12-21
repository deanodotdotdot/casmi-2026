"""For each sampled case, the library cosine of the query's spectra with the reference spectra of the answer and of the
winner (for a success, of place 2), the query's own library twins hidden (the saved runs' hide_twins.parquet): a test
of whether the two structures give different spectra, where the library holds spectra of both. Read-only; prints a
table and writes build/failure_study/cases/library.csv.

  .venv/bin/python -I pipeline/results/failure_study/scripts/cases_library.py

The cosine is the stage's own library cosine (stage.library_cosines: per query spectrum the reference spectra of the
candidate's key under the query's adduct, combined by the mean over the query spectra), not a new measure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import stage  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

CASES = ROOT / "build" / "failure_study" / "cases"
MAIN = Path("/home/dean/mass-spec")
RUN_DIR = {"casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra"),
           "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra"),
           "enveda_natural_products": MAIN / "build/evaluation_runs/enveda_natural_products/up_to_3_spectra"}
SPECTRA = {ds: MAIN / f"build/evaluation_runs/{ds}/up_to_3_spectra/spectra/spectra.parquet" for ds in RUN_DIR}


def main():
    c = pd.read_csv(ROOT / "pipeline/results/failure_study/cases.csv")
    ref = Reference(MAIN / "build/isomer_rank/reference")
    out = []
    for ds, g in c.groupby("dataset"):
        molecules = sorted(g.molecule_id)
        pos = {m: i for i, m in enumerate(molecules)}
        spec = stage.read_spectra(SPECTRA[ds], molecules)
        hidden, _ = stage.read_hide(RUN_DIR[ds] / "hide_twins.parquet", molecules, ref)
        rows = [(r.case, r.molecule_id, "answer", r.answer_key) for r in g.itertuples()] + \
               [(r.case, r.molecule_id, "winner" if r.role == "failure" else "place 2", r.other_key) for r in g.itertuples() if isinstance(r.other_key, str)]
        mol = np.array([pos[m] for _, m, _, _ in rows], np.int64)
        keys = pa.array([k for _, _, _, k in rows], pa.string())
        o = np.argsort(mol, kind="stable")
        rows = [rows[i] for i in o]
        mol, keys = mol[o], keys.take(pa.array(o))
        ki = ref.key_index(keys)
        lib, n_spec, _ = stage.library_cosines(ref, mol, ki, spec, hidden, log=lambda s: None)
        n_ref = [len(ref.spectra_of_keys(np.array([k]))) if k >= 0 else 0 for k in ki]
        for (case, m, who, k), x, n, nr in zip(rows, lib, n_spec, n_ref):
            out.append({"case": case, "dataset": ds, "molecule_id": m, "who": who, "key": k, "library_cosine": x, "query_spectra_read": int(n),
                        "reference_spectra_of_the_key": nr})
    t = pd.DataFrame(out)
    t.to_csv(CASES / "library.csv", index=False)
    w = t.pivot_table(index="case", columns="who", values="library_cosine", aggfunc="first")
    w = w.reindex(columns=["answer", "winner", "place 2"])
    print(w.round(3).to_string())


if __name__ == "__main__":
    main()
