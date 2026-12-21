"""The generator's reach with perfect retrieval on the panel's dev part (experiment 1, step 5): rankers/class3/oracle.py's
rule under a panel view. For each molecule, the library molecules the view leaves visible (the pool's in_library rows,
single-fragment SMILES) whose exact mass differs from the answer's by an edit or pair of the table (within the
generator's TOL_PPM of the answer's mass) and whose Morgan Tanimoto to the answer is at least MIN_TANIMOTO, the best
MAX_RELATIVES by Tanimoto; then predict.class3.generate on them, pairs on; reached when a candidate is the answer
(rankers.class3.oracle.is_answer). It reads the answer's structure to choose the relatives: a ceiling, never a reading.

  .venv/bin/python -I benchmark/class3_temporal/oracle.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_temporal import BUILD, EXP1  # noqa: E402

MIN_TANIMOTO = 0.3  # rankers/class3/oracle.py's
MAX_RELATIVES = 30

_W: dict = {}


def _init(lib_path: str) -> None:
    from predict.class3.generate import Generator
    z = np.load(lib_path, allow_pickle=True)
    _W.update(keys=z["keys"], smiles=z["smiles"], mass=z["mass"], fps=z["fps"], gen=Generator())
    _W["cmass"] = np.unique(np.round(_W["gen"].table.combo_mass, 6))


def _work(job: tuple) -> dict:
    from predict.class3.generate import TOL_PPM, Relative
    from predict.scorers.analogue import fingerprint, tanimoto
    from rankers.class3.oracle import is_answer
    key, smiles, M, own = job
    t0 = time.time()
    lib_mass = _W["mass"]
    tol = TOL_PPM * 1e-6 * M
    rows = set()
    for dm in _W["cmass"]:
        lo, hi = np.searchsorted(lib_mass, [M - dm - tol, M - dm + tol])
        rows.update(range(lo, hi))
    rows = np.array([r for r in sorted(rows) if _W["keys"][r] not in own], np.int64)  # its own keys never relatives (loo)
    qfp = fingerprint(smiles)
    rels = []
    if len(rows) and qfp is not None:
        T = tanimoto(qfp[None, :], _W["fps"][rows])[0]
        sel = np.flatnonzero(T >= MIN_TANIMOTO)
        sel = sel[np.lexsort((rows[sel], -T[sel]))][:MAX_RELATIVES]
        rels = [Relative(str(_W["keys"][rows[s]]), str(_W["smiles"][rows[s]]), j + 1, float(T[s])) for j, s in enumerate(sel)]
    cands = _W["gen"].candidates(M, rels, pairs=True)
    hit = next((c for c in cands if is_answer(c.smiles, smiles)), None)
    return {"molecule_key": key, "n_relatives": len(rels), "best_tanimoto": rels[0].sim if rels else np.nan, "n_candidates": len(cands),
            "reached": hit is not None, "edits": json.dumps(sorted({" + ".join(p[2]) for p in hit.provenance})) if hit else None,
            "single_edit": bool(hit and any(len(p[2]) == 1 for p in hit.provenance)), "seconds": round(time.time() - t0, 3)}


def visible_library(view, path: Path) -> int:
    """Write the view's visible library structures (keys, SMILES, exact masses, packed fingerprints; by mass) to `path`."""
    from benchmark.class3_temporal.novelty import tier_a
    A, FA = tier_a(len(os.sched_getaffinity(0)))
    lib = np.flatnonzero(A["in_library"].to_numpy())
    L = A.iloc[lib].reset_index(drop=True)
    F = np.asarray(FA[lib]).view(np.uint8).reshape(len(lib), -1)
    keep = ~L["molecule_key"].isin(view.library_hidden).to_numpy() & ~L["smiles"].str.contains(".", regex=False).to_numpy()
    keep &= F.any(axis=1)
    L, F = L[keep], F[keep]
    o = np.argsort(L["exact_mass"].to_numpy(), kind="stable")
    np.savez(path, keys=L["molecule_key"].to_numpy(object)[o], smiles=L["smiles"].to_numpy(object)[o], mass=L["exact_mass"].to_numpy()[o], fps=F[o])
    return int(keep.sum())


def reach(view, mols: pd.DataFrame, processes: int) -> tuple[pd.DataFrame, int]:
    from benchmark.class3_temporal.views import own_keys
    path = BUILD / f"oracle_library_{view.name}.npz"
    n_vis = visible_library(view, path)
    jobs = [(m["molecule_key"], m["smiles"], float(m["exact_mass"]), own_keys(m)) for m in mols.to_dict("records")]
    with get_context("spawn").Pool(processes, initializer=_init, initargs=(str(path),)) as pool:
        out = pool.map(_work, jobs, chunksize=4)
    return pd.DataFrame(out), n_vis


def main() -> None:
    from benchmark.class3_temporal.novelty import STRATA, stratum_mask
    from benchmark.class3_temporal.panel import load_panel
    from benchmark.class3_temporal.views import panel_views
    processes = len(os.sched_getaffinity(0))
    t0 = time.time()
    panel = load_panel()
    p = pd.DataFrame(panel["molecules"])
    p = p[p["split"] == "dev"].reset_index(drop=True)  # the dev part only
    rec = {"panel_sha256": json.loads((EXP1 / "panel_manifest.json").read_text())["sha256"], "min_tanimoto": MIN_TANIMOTO, "max_relatives": MAX_RELATIVES,
           "views": {}}
    per = []
    for name, v in panel_views(panel).items():
        d, n_vis = reach(v, p, processes)
        d["view"] = name
        per.append(d)
        g = {}
        for s, expr in STRATA.items():
            m = stratum_mask(p, expr)
            if m.sum():
                x = d[m]
                g[s] = {"n": int(m.sum()), "reached": int(x["reached"].sum()), "reach": round(float(x["reached"].mean()), 4),
                        "single_edit": int(x["single_edit"].sum()), "no_relative": int((x["n_relatives"] == 0).sum()),
                        "candidates_median": float(x["n_candidates"].median())}
        rec["views"][name] = {"visible_library_structures": n_vis, "groups": g}
        print(name, json.dumps(g["all"]), json.dumps(g.get("headline")), flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["reference_tier1_dev_class3"] = "results/rankers/class3/oracle_t1.json (would-be 3 44 of 1,010, would-be A 362 of 894, would-be B 38 of 242)"
    pd.concat(per, ignore_index=True).to_csv(EXP1 / "oracle_dev.csv", index=False)
    (EXP1 / "oracle.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
