"""The failure study, part `spectrum` (pipeline/results/failure_study/spectrum.md): re-run the ranking stage of the default
set (ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable), library off, on one evaluation
dataset with the inputs its saved run's record names, and keep every candidate's raw scorer values: the mean ranker
cosine and each of its three checkpoints' cosines, GLACIER's cosine, frag, loss, ana, the prior and its parts, the
shortlist flag, the score and the place. Then check that every kept row's place and key equal the saved run's.

Read-only on every build/ but this checkout's: the stage writes to build/failure_study/spectrum/<dataset>/stage, GLACIER
reads the saved run's stores and cache as stores and appends to no cache. The capture is a monkeypatch of
combiner.combine and combiner.order and of the cosine cache's combine (the approach of the earlier loss analysis,
scratchpad loss2/capture2.py), adapted to main's code.

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_capture.py DATASET [PROCESSES]

DATASET: casmi2022_transfer, casmi2017 or enveda_natural_products. Writes build/failure_study/spectrum/<dataset>_all.parquet
(one row per candidate) and <dataset>_smiles.parquet (the SMILES of the shortlisted rows and of the answers).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import annotation_kind, combiner, cosine_cache, stage, structure_prior  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402

SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
OUT = ROOT / "build" / "failure_study" / "spectrum"
SAVED = {
    "casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra/"
                               "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra/"
                      "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "enveda_natural_products": Path("/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                    "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib"),
}
MAIN = Path("/home/dean/mass-spec")

CAP: dict = {"checkpoint_cosines": []}
_combine, _order = combiner.combine, combiner.order
_share, _spread, _cache_combine = structure_prior.share_spread, annotation_kind.spread, cosine_cache.Cache.combine


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol, without=without)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


def share_spread(mol, annotated, values, wa, wp):
    s = _share(mol, annotated, values, wa, wp)
    CAP.update(share=s.copy(), ann=np.asarray(annotated, bool).copy(), np_values=np.asarray(values, float).copy())
    return s


def cache_combine(self, *a, **k):
    out = _cache_combine(self, *a, **k)
    CAP["checkpoint_cosines"].append((Path(self.path).parent.name, out.copy()))
    return out


combiner.combine, combiner.order = combine, order
structure_prior.share_spread = share_spread
cosine_cache.Cache.combine = cache_combine


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def spectra_path(rec: dict) -> Path:
    p = Path(rec["input"]["spectra"])
    return p if p.is_absolute() else MAIN / p


def main():
    ds = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    saved = SAVED[ds]
    rec = json.loads((saved / "record.json").read_text())
    if rec["config"]["weights_set"] != SET:
        raise SystemExit(f"{saved} is not a run of {SET}")
    inp = rec["input"]
    stores = [Path(d) for d in list(inp["simulations"]["stores"]) + [inp["simulations"]["cache"]]]
    stores = [d if d.is_absolute() else MAIN / d for d in stores]
    cosines = [Path(d) if Path(d).is_absolute() else MAIN / d for d in inp["cosines"]]
    ana = rec["config"]["analogue"]
    out = OUT / ds / "stage"
    t0 = time.time()
    stage.run(Path(inp["candidates"]), spectra_path(rec), out, reference=None, hide=None, weights=SET, cosines=cosines, threads=procs,
              processes=procs, analogue_reference=ana["reference"], analogue_hide=ana["hide"]["path"], structures=ana.get("structures"),
              simulations=[d for d in stores if d.is_dir()], simulation_cache=False, obtainable=rec["config"]["natural_product_flags"]["table"],
              log=lambda s: print(f"[{ds}] {s}", flush=True))
    print(f"[{ds}] stage {time.time() - t0:.0f} s", flush=True)

    # the check: every kept row of the saved run, the same key at the same place
    a = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(saved / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all() \
        and (a["rank"].values == b["rank"].values).all()
    dmax = float(np.abs(a.score.values - b.score.values).max()) if len(a) == len(b) else float("nan")
    print(f"[{ds}] CHECK against the saved run's ranked.parquet: rows {len(a)} vs {len(b)}, same keys at the same places {same}, "
          f"max |score difference| {dmax:.2e}", flush=True)

    cand = Path(inp["candidates"]) / "candidates.parquet"
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", *S.ANNOTATION_FLAGS]
    c = pq.read_table(cand, columns=cols).to_pandas()
    mol = CAP["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicate keys dropped: {len(c)} rows vs {len(mol)}; this script assumes none")
    cfg, sc, cl = CAP["cfg"], CAP["scores"], CAP["cols"]
    short = np.zeros(len(mol), bool)
    short[CAP["short"]] = True
    rank = ranks(mol, CAP["perm"])
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "formula_key": c.formula_key.values,
                      "formula_rank": c.formula_rank.values, "formula_llr": c.formula_llr.values, "annotated": CAP["ann"],
                      "np_value": CAP["np_values"], "prior": CAP["prior"]})
    for k in ("formula", "spectral", "simulated", "fragment", "analogue"):
        t[k] = cl[k]
    for k in ("cosine", "glacier", "frag", "loss", "ana"):
        t["raw_" + k] = sc[k]
    names = [n for n, _ in CAP["checkpoint_cosines"]]
    print(f"[{ds}] checkpoint caches read: {names}", flush=True)
    for n, v in CAP["checkpoint_cosines"]:
        t["cos_" + n] = v
    chk = np.nanmax(np.abs(np.mean([v for _, v in CAP["checkpoint_cosines"]], axis=0) - t.raw_cosine.values))
    print(f"[{ds}] mean of the checkpoints' cosines = the scorer's cosine: max |diff| {chk:.2e}", flush=True)
    t["score"] = CAP["total"]
    t["shortlisted"] = short
    t["rank"] = rank
    wt = {k: (float(v) if np.ndim(v) == 0 else "per molecule") for k, v in cfg.weights.items()}
    print(f"[{ds}] weights {wt}; lambda {cfg.lam}", flush=True)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    t["is_answer"] = [k in acc.get(m, ()) for m, k in zip(t.molecule_id.values, t.key.values)]
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / f"{ds}_all.parquet", index=False)
    keep = np.flatnonzero(short | t.is_answer.values)
    sm = stage.smiles_of(cand, keep)
    pd.DataFrame({"molecule_id": c.molecule_id.values[keep], "key": c.key.values[keep], "smiles": sm}).to_parquet(OUT / f"{ds}_smiles.parquet", index=False)
    (OUT / f"{ds}_capture.json").write_text(json.dumps({"dataset": ds, "saved_run": str(saved), "same_places": bool(same), "max_score_difference": dmax,
                                                        "rows": int(len(t)), "weights": wt, "lambda": float(cfg.lam) if np.ndim(cfg.lam) == 0 else None,
                                                        "checkpoints": names, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"[{ds}] wrote {len(t):,} rows; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
