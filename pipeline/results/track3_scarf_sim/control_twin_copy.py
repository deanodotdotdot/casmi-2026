"""Positive control for the Phase 0 oracle of track3_scarf_sim (added after the audit's run; the audit is unchanged).

The oracle compares each query spectrum with OTHER real spectra of the answer (hide_noref rows minus hide_twins rows).
This control compares each query spectrum with its OWN copy in the reference file (the molecule's hide_twins rows of
the same adduct, the copies of the query acquisition), through the same similarity function and the same reading of
the query. If the function and the data are read correctly, the similarity is close to 1.

Covered molecules of the audit's per-molecule table only, development folds 0 to 4, no CASMI file. CPU, one process.
  .venv/bin/python -I pipeline/results/track3_scarf_sim/control_twin_copy.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    spec = importlib.util.spec_from_file_location("phase0_ceiling", HERE / "phase0_ceiling.py")
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(P.INPUTS / "isomer_rank" / "reference")
    add = np.asarray(ref.spectrum_adduct)
    mt = pd.read_parquet(HERE / "phase0_oracle_per_molecule.parquet")
    out: dict = {"what": __doc__.split("\n\n")[1].replace("\n", " "), "by_dataset": {}}
    for ds in P.DC.DEV_DATASETS:
        P.DC.assert_no_casmi([ds])
        mols = sorted(mt[(mt.dataset == ds) & mt.covered & mt.dev04].molecule_id)
        ents, metas, _ = P.read_glacier_queries(ds, mols)
        noref, twins = P.read_hides(ds, ref)
        own = []
        for m in mols:
            tw = twins.get(m, np.zeros(0, np.int64))
            for e, md in zip(ents.get(m, []), metas.get(m, [])):
                code = ref.adduct_code.get(md["adduct"], -1)
                c = tw[add[tw] == code]
                if len(c) == 0:
                    continue
                own.append(max(P.hyb(e[0], e[1], e[2], *P.ref_peaks(ref, int(r))) for r in c))
        b = np.asarray(own, np.float64)
        out["by_dataset"][ds] = {"query_spectra_with_own_copy": int(len(b)),
                                 "median_similarity_to_own_copy": round(float(np.median(b)), 4) if len(b) else None,
                                 "share_at_least_0_95": round(float((b >= 0.95).mean()), 4) if len(b) else None,
                                 "share_at_least_0_80": round(float((b >= 0.80).mean()), 4) if len(b) else None,
                                 "min": round(float(b.min()), 4) if len(b) else None}
        print(ds, out["by_dataset"][ds], flush=True)
    (HERE / "control_twin_copy.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
