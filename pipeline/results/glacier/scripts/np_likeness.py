"""How natural-product-like the selected PubChem-only isomers are (Ertl's NP-likeness, RDKit Contrib NP_Score), beside
the anchors they were chosen against and CASMI 2022 transfer's answers (PubChem-only and annotated).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/glacier/scripts/np_likeness.py --table <simulated_v1_molecules.parquet>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

N, SEED = 20000, 0
_MODEL = None


def _score(smiles: str):
    global _MODEL
    from rdkit import Chem, RDConfig, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if _MODEL is None:
        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import npscorer
        _MODEL = (npscorer, npscorer.readNPModel())
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return None if m is None else float(_MODEL[0].scoreMol(m, _MODEL[1]))


def summary(x):
    x = np.asarray([v for v in x if v is not None], float)
    q = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2), "p10": round(float(q[0]), 2), "p25": round(float(q[1]), 2), "median": round(float(q[2]), 2),
            "p75": round(float(q[3]), 2), "p90": round(float(q[4]), 2), "share_above_0": round(float((x > 0).mean()), 3), "share_above_1": round(float((x > 1).mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="the anchors: simulated_v1_molecules.parquet")
    ap.add_argument("--selected", default=str(ROOT / "build" / "glacier" / "isomers" / "selected.parquet"))
    ap.add_argument("--evaluation", default=None, help="the evaluation build (default: this checkout's build/evaluation)")
    ap.add_argument("--per-molecule", default=str(ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"))
    ap.add_argument("--processes", type=int, default=24)
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sel = pq.read_table(a.selected, columns=["smiles", "chosen_by", "outranks_an_anchor"]).to_pandas()
    anc = pq.read_table(a.table, columns=["smiles"]).to_pandas()
    sets = {"anchors (annotated, simulated before)": anc.smiles.to_numpy()[rng.choice(len(anc), N, replace=False)]}
    for by in ("confusion", "random"):
        s = sel[sel.chosen_by == by].smiles.to_numpy()
        sets[f"selected isomers, chosen by {by}"] = s[rng.choice(len(s), min(N, len(s)), replace=False)]
    s = sel[sel.outranks_an_anchor].smiles.to_numpy()
    sets["selected isomers that outrank an anchor"] = s[rng.choice(len(s), min(N, len(s)), replace=False)]
    from pipeline.evaluation import catalog
    root = Path(a.evaluation) if a.evaluation else catalog.BUILD
    ans = catalog.answers("casmi2022_transfer", root).drop_duplicates("case_id")
    pm = pd.read_csv(a.per_molecule)
    pm = pm[(pm.dataset == "casmi2022_transfer") & (pm.view == "up_to_3_spectra")].set_index("case_id")
    ans = ans[ans.case_id.isin(pm.index)]
    po = ans.case_id.map(pm.pubchem_only.astype(str).str.lower().isin(["true", "1"])).astype(bool).to_numpy()
    sets["CASMI 2022 answers, PubChem-only"] = ans.answer_smiles.to_numpy()[po]
    sets["CASMI 2022 answers, annotated"] = ans.answer_smiles.to_numpy()[~po]
    out = {}
    with get_context("spawn").Pool(a.processes) as pool:
        for name, smi in sets.items():
            out[name] = summary(pool.map(_score, list(smi), chunksize=200))
            print(f"{name}: {out[name]}", flush=True)
    doc = {"what": "Ertl's natural-product-likeness (RDKit Contrib NP_Score) of the selected isomers beside the anchors and CASMI 2022 transfer's answers",
           "written": time.strftime("%Y-%m-%d %H:%M"), "sample": N, "seed": SEED, "sets": out, "seconds": round(time.time() - t0, 1)}
    (ROOT / "pipeline" / "results" / "glacier" / "isomers_np_likeness.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
