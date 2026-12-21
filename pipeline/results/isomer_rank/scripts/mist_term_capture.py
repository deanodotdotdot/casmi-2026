"""Re-run the ranking stage's default set (ranker-glacier-fragments-analogues), library off, on one evaluation dataset
with the inputs of the pubchem-only-share reading, and keep every candidate's raw scorer values, its shortlist flag and
its full rank (the stage writes only the first 100). Read-only on every shared build/: the stage's output goes to this
checkout's build/isomer_rank/mist_term/capture/, GLACIER's simulations are read from the stores and caches (no cache is
appended to). A copy of the loss decomposition's capture script (17 November 2026), its output moved.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_capture.py DATASET [IDS_FILE]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path("/home/dean/mass-spec")  # the shared inputs, read-only
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import combiner, score as S  # noqa: E402
from pipeline.isomer_rank import stage  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402

SCR = Path(__file__).resolve().parents[4] / "build" / "isomer_rank" / "mist_term" / "capture"
BR = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
SET = "ranker-glacier-fragments-analogues"
STORES = [ROOT / "build/glacier/simulations/MH_35eV", ROOT / "build/simulated_feature/simulations/MH_35eV",
          ROOT / "build/glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), ROOT / "build/glacier/cache/MH_35eV"]

CAP: dict = {}
_combine, _order = combiner.combine, combiner.order


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


combiner.combine, combiner.order = combine, order


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def main():
    ds = sys.argv[1]
    keep_ids = None
    if len(sys.argv) > 2:  # a file of molecule ids whose rows are kept in the output
        keep_ids = set(Path(sys.argv[2]).read_text().split())
    run = BR / ds / "up_to_3_spectra"
    rec_old = __import__("json").loads((run / f"isomer_rank_{SET.replace('-', '_')}_nolib" / "record.json").read_text())
    spectra = rec_old["input"]["spectra"]
    cosines = rec_old["input"]["cosines"]
    out = SCR / "runs" / ds
    t0 = time.time()
    stage.run(run / "formula_to_isomer", spectra, out, reference=None, hide=None, weights=SET, cosines=cosines, threads=2, processes=3,
              analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
              simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, log=lambda s: print(f"[{ds}] {s}", flush=True))
    print(f"[{ds}] stage {time.time() - t0:.0f} s", flush=True)
    # the check: the same first 100 as the reading's run
    a = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(run / f"isomer_rank_{SET.replace('-', '_')}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    same_keys = (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all() and (a["rank"].values == b["rank"].values).all()
    print(f"[{ds}] check against the reading's ranked.parquet: rows {len(a)} vs {len(b)}, same order {same_keys}, "
          f"max |score diff| {np.abs(a.score.values - b.score.values).max() if len(a) == len(b) else 'n/a'}", flush=True)
    # the per-candidate table
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", *S.ANNOTATION_FLAGS]
    c = pq.read_table(run / "formula_to_isomer" / "candidates.parquet", columns=cols).to_pandas()
    mol = CAP["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicates dropped: {len(c)} rows vs {len(mol)}; this script assumes none")
    cfg = CAP["cfg"]
    sc, cl = CAP["scores"], CAP["cols"]
    short = np.zeros(len(mol), bool)
    short[CAP["short"]] = True
    rank = ranks(mol, CAP["perm"])
    s1 = CAP["prior"] + cl["formula"] + cl["spectral"]
    perm1, _ = S.order(mol, s1, CAP["formula_rank"], None)
    ranker_rank = ranks(mol, perm1)
    print(f"[{ds}] shortlist = first 100 by the ranker's score: {bool(((ranker_rank <= 100) == short).all())}; "
          f"weights {dict((k, float(v)) for k, v in cfg.weights.items())}", flush=True)
    sel = np.ones(len(mol), bool) if keep_ids is None else c.molecule_id.isin(keep_ids).to_numpy()
    c = c[sel]
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "formula_key": c.formula_key.values,
                      "formula_rank": c.formula_rank.values, "formula_llr": c.formula_llr.values,
                      "pmid_count": c.pmid_count.values, "patent_count": c.patent_count.values,
                      "annotated": c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).values})
    del c
    t["prior"] = CAP["prior"][sel]
    for k in ("formula", "spectral", "simulated", "fragment", "analogue"):
        t[k] = cl[k][sel]
    for k in ("cosine", "glacier", "frag", "loss", "ana"):
        t["raw_" + k] = sc[k][sel]
    t["score"] = CAP["total"][sel]
    t["shortlisted"] = short[sel]
    t["rank"] = rank[sel]
    t["ranker_rank"] = ranker_rank[sel]
    t.to_parquet(SCR / "runs" / f"{ds}_all.parquet", index=False)
    print(f"[{ds}] wrote {len(t):,} rows; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
