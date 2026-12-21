"""Re-run the ranking stage of the default set (ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable),
library off, on one evaluation dataset, with the inputs that the saved run's record.json names, and keep every
candidate's raw scorer values, the weighted columns, the prior's parts and its full place (not only the first 100).

Adapted from the study's earlier capture2.py to main's code: the stage is main's (this checkout), and the hooks wrap
combiner.combine, combiner.order, structure_prior.columns, structure_prior.share_spread and annotation_kind.spread
without changing what they return. Read-only on every other checkout's build/: GLACIER's stores and the saved run's
cache are read as stores, and no cache is appended to (simulation_cache False). Writes to this checkout's
build/failure_study/cases/<dataset>/.

  OMP_NUM_THREADS=3 .venv/bin/python -I pipeline/results/failure_study/scripts/cases_capture.py DATASET [PROCESSES]

Checks, printed: the first 100 places of every molecule equal the saved run's ranked.parquet (keys and order), and the
prior equals the class term (with the NP share, npflag and npobt spreads) plus lambda * pop.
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

from pipeline.isomer_rank import annotation_kind, combiner, score as S, stage, structure_prior  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
SAVED = {  # the protocol's saved runs of the set, library off
    "casmi2022_transfer": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2022_transfer/up_to_3_spectra/"
                               "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "casmi2017": Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined/casmi2017/up_to_3_spectra/"
                      "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"),
    "enveda_natural_products": Path("/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/"
                                    "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable_nolib"),
}
OUT = ROOT / "build" / "failure_study" / "cases"

CAP: dict = {"spreads": []}
_combine, _order = combiner.combine, combiner.order
_columns, _share, _spread = structure_prior.columns, structure_prior.share_spread, annotation_kind.spread


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


def columns(smiles, processes=1, sa=True):
    v = _columns(smiles, processes, sa)
    CAP["np_values"] = v[:, 0].copy()
    return v


def share_spread(mol, annotated, values, wa, wp):
    s = _share(mol, annotated, values, wa, wp)
    CAP["share"] = s.copy()
    CAP["ann"] = np.asarray(annotated, bool).copy()
    return s


def spread(annotated, is_flagged, w):
    s = _spread(annotated, is_flagged, w)
    CAP["spreads"].append((float(w), np.asarray(is_flagged, bool).copy(), s.copy()))  # npflag first, then npobt
    return s


combiner.combine, combiner.order = combine, order
structure_prior.columns, structure_prior.share_spread, annotation_kind.spread = columns, share_spread, spread


def absolute(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else MAIN / p


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def main():
    ds = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    saved = SAVED[ds]
    rec = json.loads((saved / "record.json").read_text())
    if rec["config"]["weights_set"] != SET:
        raise SystemExit(f"{saved} is not a run of {SET}")
    inp, conf = rec["input"], rec["config"]
    sims = inp["simulations"]
    stores = [str(absolute(s)) for s in list(sims["stores"]) + [sims["cache"]] if absolute(s).is_dir()]  # the run's cache read as a store
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stage.run(absolute(inp["candidates"]), str(absolute(inp["spectra"])), out / "stage", reference=None, hide=None, weights=SET,
              cosines=[str(absolute(c)) for c in inp["cosines"]], threads=procs, processes=procs,
              analogue_reference=conf["analogue"]["reference"], analogue_hide=conf["analogue"]["hide"]["path"], structures=None,
              simulations=stores, simulation_cache=False, obtainable=conf["natural_product_flags"]["table"],
              log=lambda s: print(f"[{ds}] {s}", flush=True))
    print(f"[{ds}] stage {time.time() - t0:.0f} s", flush=True)
    a = pq.read_table(out / "stage" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(saved / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all() \
        and (a["rank"].values == b["rank"].values).all()
    print(f"[{ds}] CHECK against the saved run's ranked.parquet: rows {len(a)} vs {len(b)}, same keys in the same order {same}, "
          f"max |score diff| {np.abs(a.score.values - b.score.values).max() if len(a) == len(b) else 'n/a'}", flush=True)
    cand = absolute(inp["candidates"]) / "candidates.parquet"
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", "n_taxa", *S.ANNOTATION_FLAGS]
    c = pq.read_table(cand, columns=cols).to_pandas()
    mol = CAP["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicates dropped: {len(c)} rows vs {len(mol)}; this script assumes none")
    cfg = CAP["cfg"]
    sc, cl = CAP["scores"], CAP["cols"]
    ann = CAP["ann"]
    n_mol = int(mol.max()) + 1
    lam = float(cfg.lam)
    pop = S.pop(c.pmid_count.values, c.patent_count.values)
    (w_flag, flagged, s_flag), (w_obt, obtainable, s_obt) = CAP["spreads"]
    class_plain = S.class_term(ann, mol, S.Q, n_mol)
    class_np = S.class_term(ann, mol, S.Q, n_mol, CAP["share"])
    class_all = S.class_term(ann, mol, S.Q, n_mol, CAP["share"] * s_flag * s_obt)
    chk = np.abs(class_all + lam * pop - CAP["prior"]).max()
    print(f"[{ds}] CHECK prior = class(share * npflag * npobt) + lambda * pop: max |diff| {chk:.2e}", flush=True)
    short = np.zeros(len(mol), bool)
    short[CAP["short"]] = True
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "formula_key": c.formula_key.values,
                      "formula_rank": c.formula_rank.values, "formula_llr": c.formula_llr.values, "pmid_count": c.pmid_count.values,
                      "patent_count": c.patent_count.values, "n_taxa": c.n_taxa.values, "annotated": ann, "coconut_or_taxonomy": flagged,
                      "obtainable": obtainable, "np_likeness": CAP["np_values"]})
    for f in S.ANNOTATION_FLAGS:
        t[f] = c[f].fillna(False).astype(bool).values if c[f].dtype == object or c[f].dtype == bool else c[f].notna().values
    t["prior"] = CAP["prior"]
    t["prior_pop"] = lam * pop
    t["prior_class_equal"] = class_plain
    t["prior_class_np"] = class_np
    t["prior_class_all"] = class_all
    for k in ("formula", "spectral", "simulated", "fragment", "analogue"):
        t[k] = cl[k]
    for k in ("cosine", "glacier", "frag", "loss", "ana"):
        t["raw_" + k] = sc[k]
    t["score"] = CAP["total"]
    t["shortlisted"] = short
    t["place"] = ranks(mol, CAP["perm"])
    t.to_parquet(out / "all.parquet", index=False)
    print(f"[{ds}] wrote {len(t):,} rows to {out / 'all.parquet'}; weights {dict((k, float(np.asarray(v))) for k, v in cfg.weights.items())}, "
          f"lambda {lam}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
