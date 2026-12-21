"""How many answers of the timsTOF development sets keep a visible timsTOF reference spectrum with their twins hidden
(folds 0-4, any adduct), and from which source; and how many of those spectra record exactly one energy (the only
ones a composite can take). Writes `timstof_refs_twins.json`. No CASMI file is read.

  .venv/bin/python -I pipeline/results/track1a_energy_merged_refs/check_timstof_refs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    t = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=["observation_key", "instrument_class", "ingest_lib", "collision_energy_ev"])
    rows = ref.spectra_of_observation_keys(t.column("observation_key").to_pylist())
    inst = np.empty(ref.n, object)
    src = np.empty(ref.n, object)
    n_en = np.zeros(ref.n, np.int64)
    inst[rows] = np.asarray(t.column("instrument_class").to_pylist(), object)
    src[rows] = np.asarray(t.column("ingest_lib").to_pylist(), object)
    n_en[rows] = [0 if e is None else len(e) for e in t.column("collision_energy_ev").to_pylist()]
    del t
    molecules = pd.read_parquet(INPUTS / "dev04_cube" / "molecules.parquet", columns=["molecule_id", "dataset", "fold"])
    base = pd.read_parquet(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer"])
    out = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        m = molecules[(molecules.dataset == ds) & molecules.fold.astype(str).isin(list("01234"))]
        mols = sorted(m.molecule_id.astype(str))
        pos = {x: i for i, x in enumerate(mols)}
        ans = base[(base.dataset == ds) & base.is_answer & base.molecule_id.astype(str).isin(pos)].drop_duplicates("molecule_id")
        hidden, _ = LM.read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_twins.parquet", mols, ref)
        hs = set(hidden.tolist())
        with_tims, sources, single = 0, {}, 0
        for mid, key in zip(ans.molecule_id.astype(str), ans.key.astype(str)):
            vis = [int(x) for x in ref.spectra_of_keys(ref.key_index([key])) if pos[mid] * ref.n + int(x) not in hs]
            tims = [x for x in vis if inst[x] == "timsTOF"]
            with_tims += bool(tims)
            for x in tims:
                sources[str(src[x])] = sources.get(str(src[x]), 0) + 1
                single += int(n_en[x] == 1)
        out[ds] = {"answers_in_candidates": int(len(ans)), "answers_with_a_visible_timstof_reference": int(with_tims),
                   "visible_timstof_spectra_by_source": sources, "of_which_with_exactly_one_energy": int(single)}
        print(ds, out[ds])
    (HERE / "timstof_refs_twins.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
