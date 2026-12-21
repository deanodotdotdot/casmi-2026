"""The failure study, part `models`: re-run the ranking stage of the default set
(ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable), library off, on one evaluation dataset,
with the inputs its saved run names (that run's record.json), and keep every candidate's raw scorer values: the
three checkpoints' cosines one by one and their mean, GLACIER's cosine (shortlisted rows), the fragment, loss and
analogue scorers, the prior, the shortlist's score and place, and the full place. Then check the order against the
saved run's ranked.parquet: the same keys at the same places for every molecule, or the script stops.

Read-only on every build/ but this worktree's: GLACIER reads the saved run's stores and cache as stores and appends to
no cache (a structure no store holds would be simulated in memory only).

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/failure_study/scripts/capture.py DATASET [PROCESSES]

DATASET: casmi2022_transfer, casmi2017 or enveda_natural_products. Writes build/failure_study/models/<dataset>_all.parquet
(one row per candidate) and <dataset>_smiles.parquet in this checkout.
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

from pipeline.isomer_rank import combiner, score as S, shortlist  # noqa: E402
from pipeline.isomer_rank import stage, structure_prior, annotation_kind, cosine_cache  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
RUNS = {
    "casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra/"
                               "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra/"
                      "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "enveda_natural_products": MAIN / "build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                      "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib",
}
OUT = ROOT / "build" / "failure_study" / "models"
CHECKPOINTS = ("sim67", "sim50", "final30")

CAP: dict = {"parts": []}
_combine, _order, _rows = combiner.combine, combiner.order, shortlist.rows
_columns, _share, _spread = structure_prior.columns, structure_prior.share_spread, annotation_kind.spread
_cache_combine = cosine_cache.Cache.combine


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


def rows_(mol, s1, formula_rank, n, first=None):
    CAP["s1"] = np.asarray(s1, float).copy()
    return _rows(mol, s1, formula_rank, n, first=first)


def columns(smiles, processes=1, sa=True):
    v = _columns(smiles, processes, sa)
    CAP["np_values"] = v[:, 0].copy()
    return v


def share_spread(mol, annotated, values, wa, wp):
    s = _share(mol, annotated, values, wa, wp)
    CAP["ann"] = np.asarray(annotated, bool).copy()
    return s


def spread(annotated, is_flagged, w):
    s = _spread(annotated, is_flagged, w)
    CAP.setdefault("spreads", []).append(np.asarray(is_flagged, bool).copy())
    return s


def cache_combine(self, *a, **k):
    v = _cache_combine(self, *a, **k)
    CAP["parts"].append((str(self.path), v.copy()))
    return v


combiner.combine, combiner.order, shortlist.rows = combine, order, rows_
structure_prior.columns, structure_prior.share_spread, annotation_kind.spread = columns, share_spread, spread
cosine_cache.Cache.combine = cache_combine


def places(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def absolute(p):
    p = Path(p)
    return p if p.is_absolute() else MAIN / p


def main():
    ds = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    run = RUNS[ds]
    rec = json.loads((run / "record.json").read_text())
    inp, cf = rec["input"], rec["config"]
    if cf["weights_set"] != SET:
        raise SystemExit(f"{run} ran {cf['weights_set']}, not {SET}")
    sims = inp["simulations"]
    stores = [str(absolute(d)) for d in list(sims["stores"]) + [sims["cache"]] if absolute(d).is_dir()]
    out = OUT / "runs" / ds
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stage.run(absolute(inp["candidates"]), absolute(inp["spectra"]), out, reference=None, hide=None, weights=SET,
              cosines=[str(absolute(c)) for c in inp["cosines"]], threads=1, processes=procs,
              analogue_reference=cf["analogue"]["reference"], analogue_hide=cf["analogue"]["hide"]["path"], structures=None,
              simulations=stores, simulation_cache=False, obtainable=cf["natural_product_flags"]["table"],
              log=lambda s: print(f"[{ds}] {s}", flush=True))
    print(f"[{ds}] stage {time.time() - t0:.0f} s", flush=True)
    a = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all() \
        and (a["rank"].values == b["rank"].values).all()
    dmax = float(np.abs(a.score.values - b.score.values).max()) if len(a) == len(b) else float("nan")
    print(f"[{ds}] CHECK against the saved run's ranked.parquet: rows {len(a)} vs {len(b)}, same keys at the same places {same}, "
          f"max |score diff| {dmax:.2e}", flush=True)
    if not same:
        raise SystemExit(f"[{ds}] the re-run does not reproduce the saved run")
    cand = absolute(inp["candidates"]) / "candidates.parquet"
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", "n_taxa", *S.ANNOTATION_FLAGS]
    c = pq.read_table(cand, columns=cols).to_pandas()
    mol = CAP["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicates dropped: {len(c)} rows vs {len(mol)}; this script assumes none")
    sc, cl = CAP["scores"], CAP["cols"]
    ann = CAP["ann"]
    if not (ann == c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).values).all():
        raise SystemExit("the class differs from the flags")
    parts = CAP["parts"]
    if len(parts) != 3:
        raise SystemExit(f"expected three cosine caches read, got {len(parts)}")
    short = np.zeros(len(mol), bool)
    short[CAP["short"]] = True
    rank = places(mol, CAP["perm"])
    perm1, _ = S.order(mol, CAP["s1"], CAP["formula_rank"], None)
    ranker_rank = places(mol, perm1)
    print(f"[{ds}] shortlist = first 100 by the shortlist's score: {bool(((ranker_rank <= 100) == short).all())}", flush=True)
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "formula_key": c.formula_key.values,
                      "formula_rank": c.formula_rank.values, "formula_llr": c.formula_llr.values,
                      "pmid_count": c.pmid_count.values, "patent_count": c.patent_count.values, "n_taxa": c.n_taxa.values,
                      "annotated": ann, "flagged": CAP["spreads"][0], "obtainable": CAP["spreads"][1] if len(CAP["spreads"]) > 1 else False,
                      "np_value": CAP["np_values"]})
    for f in S.ANNOTATION_FLAGS:
        t["flag_" + f] = c[f].fillna(False).astype(bool).values
    t["prior"] = CAP["prior"]
    for k in ("formula", "spectral", "simulated", "fragment", "analogue"):
        t[k] = cl[k]
    for k in ("cosine", "glacier", "frag", "loss", "ana"):
        t["raw_" + k] = sc[k]
    for name, (path, v) in zip(CHECKPOINTS, parts):
        if name not in path:
            raise SystemExit(f"cache {path} is not {name}'s")
        t["cos_" + name] = v[: len(mol)] if len(v) == len(mol) else np.nan
    t["shortlist_score"] = CAP["s1"]
    t["score"] = CAP["total"]
    t["shortlisted"] = short
    t["rank"] = rank
    t["ranker_rank"] = ranker_rank
    t.to_parquet(OUT / f"{ds}_all.parquet", index=False)
    sm = pq.read_table(cand, columns=["molecule_id", "key", "smiles"]).to_pandas()
    sm.to_parquet(OUT / f"{ds}_smiles.parquet", index=False)
    (OUT / f"{ds}_check.json").write_text(json.dumps({"dataset": ds, "saved_run": str(run), "rows": len(a), "same_order": bool(same),
                                                       "max_score_diff": dmax, "candidates": int(len(t))}, indent=1) + "\n")
    print(f"[{ds}] wrote {len(t):,} rows; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
