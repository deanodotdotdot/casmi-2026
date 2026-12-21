"""A sanity read of the vendored ICEBERG (predict/scorers/iceberg) on real spectra, beside GLACIER on the same groups, as
rankers/glacier/sanity.py read GLACIER: GLACIER-clean tier-2 molecules (class2 table) whose answer is among S4's first 100
and who have an [M+H]+ query spectrum; the answer and up to 9 rivals of its heavy-atom composition among the 100, each
simulated as [M+H]+ at 35 eV (QTOF) and compared with the molecule's first [M+H]+ spectrum by the scorers' comparison
(GLACIER's measured_of and cosine); the answer's within-group AUC and top-1 rate against a random order.

  PYTHON_CPU_COUNT=6 .venv/bin/python -I rankers/iceberg/sanity.py --molecules 50 --out results/rankers/iceberg/sanity.json

Both simulators write to caches of their own under build/rankers/iceberg/ (sanity_cache/, sanity_glacier_cache/).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BENCH_BUILD, BUILD, MERGE_BUILD, dump, git_commit, key_smiles, log, read_ids  # noqa: E402

ENERGY = 35.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--molecules", type=int, default=50)
    ap.add_argument("--rivals", type=int, default=9)
    ap.add_argument("--keep-ids", default=str(BUILD / "glacier" / "clean_ids.txt"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.iceberg._scorer as S
    from predict.scorers import Context
    from predict.scorers.glacier import _scorer as GS
    os.environ[S.SIM_CACHE_ENV] = str(BUILD / "iceberg" / "sanity_cache")
    os.environ[GS.SIM_CACHE_ENV] = str(BUILD / "iceberg" / "sanity_glacier_cache")
    os.environ[S.MAX_WORKERS_ENV] = str(a.workers)
    keep = read_ids(a.keep_ids)
    tab = pd.read_parquet(MERGE_BUILD / "rerank_t2.parquet", columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    tab = tab[tab["condition"] == "class2"]
    tab["molecule_id"] = tab["molecule_id"].astype(str)
    tab = tab[tab["molecule_id"].isin(keep)]
    smiles = key_smiles()
    q = pd.read_parquet(BENCH_BUILD / "tier2_queries.parquet")
    q["molecule_id"] = q["molecule_id"].astype(str)
    q = q[q["adduct"] == "[M+H]+"].drop_duplicates("molecule_id")
    ans = tab[tab["is_answer"]].drop_duplicates("molecule_id")
    ids = sorted(set(ans["molecule_id"]) & set(q["molecule_id"]))
    ids = list(np.random.default_rng(0).choice(ids, size=min(a.molecules, len(ids)), replace=False))
    groups = []
    for mid in ids:
        g = tab[tab["molecule_id"] == mid].sort_values("position")
        r = ans[ans["molecule_id"] == mid].iloc[0]
        rivals = g[(g["composition"] == r["composition"]) & ~g["is_answer"]].head(a.rivals)
        if rivals.empty:
            continue
        row = q[q["molecule_id"] == mid].iloc[0]
        m = GS.measured_of(row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"], "[M+H]+", None)
        if m is None:
            continue
        groups.append({"molecule_id": mid, "smiles": [smiles[k] for k in [r["candidate_key"]] + rivals["candidate_key"].tolist()], "spectrum": m})
    doc = {"git_commit": git_commit(), "keep_ids": a.keep_ids, "molecules": len(groups), "rivals": a.rivals, "energy": ENERGY, "instrument": "QTOF",
           "sample": "GLACIER-clean tier-2 molecules with an [M+H]+ spectrum and the answer among S4's first 100, seed 0", "simulators": {}}
    ice = S.IcebergScorer()
    ice.prepare(Context("benchmark", processes=a.workers, log=log))
    gl = GS.GlacierScorer()
    gl.prepare(Context("benchmark", processes=4, log=log))
    for name in ("iceberg", "glacier"):
        t = time.time()
        if name == "iceberg":
            pairs = [(s, "[M+H]+", ENERGY) for grp in groups for s in grp["smiles"]]
            ice.simulate(pairs, a.workers, log)
            sims = ice.sims
        else:
            pairs = [(s, "[M+H]+", ENERGY) for grp in groups for s in grp["smiles"]]
            gl.simulate(pairs, log)
            sims = gl.sims
        secs = time.time() - t
        aucs, top1, rnd, ca, cr, none = [], [], [], [], [], 0
        for grp in groups:
            c = np.array([GS.cosine(grp["spectrum"], *sims[(s, "[M+H]+", ENERGY)]) if sims[(s, "[M+H]+", ENERGY)] is not None else np.nan
                          for s in grp["smiles"]])
            none += int(np.isnan(c).sum())
            riv = c[1:][~np.isnan(c[1:])]
            if np.isnan(c[0]) or len(riv) == 0:
                continue
            aucs.append(float(np.mean((c[0] > riv) + 0.5 * (c[0] == riv))))
            top1.append(float(c[0] > riv.max()))
            rnd.append(1.0 / (len(riv) + 1))
            ca.append(float(c[0]))
            cr.append(float(riv.mean()))
        doc["simulators"][name] = {"groups": len(aucs), "auc_within": round(float(np.mean(aucs)), 4), "top1": round(float(np.mean(top1)), 4),
                                   "random_auc": 0.5, "random_top1": round(float(np.mean(rnd)), 4), "mean_cosine_answer": round(float(np.mean(ca)), 4),
                                   "mean_cosine_rivals": round(float(np.mean(cr)), 4), "unsimulated": none, "simulations": len(set(pairs)),
                                   "seconds": round(secs, 1)}
        log(f"{name}: {doc['simulators'][name]}")
    dump(doc, Path(a.out))


if __name__ == "__main__":
    main()
